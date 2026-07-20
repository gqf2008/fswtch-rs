# FFI 封装参考(第二批):批量挂断 / ACL / DB / NAT / callstate

> 状态:**已落地**。本文档是 `fswtch` 已发布 safe 封装的参考手册。
> 续 [ffi-gap-wrappers.md](ffi-gap-wrappers.md)(第一批:`core` 运行时计数 + `execute_api`)。
> 覆盖五个"模块开发者高频用到"的子系统,均已对照源码逐项核实。

涉及源码:`crates/fswtch/src/{core,network_list,core_db,nat,channel,status}.rs`。

---

## Patch C — 批量挂断(`hupall` 家族 + `HupType`)

按 endpoint / channel variable 匹配并批量挂断 session。源码:`core.rs`(函数)+ `status.rs`(`HupType`)。

### `HupType`(位掩码,`status.rs`)

`switch_hup_type_t` 是**位掩码**(不是互斥枚举)。`HupType` 是其 `#[repr(transparent)]`
newtype,实现 `BitOr` / `BitOrAssign` / `BitAnd` / `Not`,用 `|` 组合:

```rust
pub struct HupType(pub(crate) sys::switch_hup_type_t);

impl HupType {
    pub const NONE: Self;     // SHT_NONE
    pub const UNANSWERED: Self; // SHT_UNANSWERED (1<<0)
    pub const ANSWERED: Self;   // SHT_ANSWERED   (1<<1)
    pub const fn contains(self, flag: Self) -> bool;
}
```

`ANSWERED | UNANSWERED` 匹配两腿,等价于上游 `switch_core_session_hupall_matching_var`
宏(`#define`,bindgen 不生成,Rust 侧靠组合两个 `_ans` 变体复刻)。

### `hupall*` 函数(`core.rs`,re-export 于 `lib.rs`)

| fswtch 函数 | 包装的 `switch_*` | 返回 |
|---|---|---|
| `hupall(cause: Cause)` | `switch_core_session_hupall` | `void` —— 挂断**全部** session(典型用于 `SYSTEM_SHUTDOWN`) |
| `hupall_endpoint(endpoint: &EndpointInterfaceRef, cause: Cause)` | `switch_core_session_hupall_endpoint` | `void` —— 挂断某 endpoint 的全部腿(模块卸载时收尾) |
| `hupall_matching_var(var_name, var_val, cause, hup_type) -> Result<u32>` | `switch_core_session_hupall_matching_var_ans` | 返回挂断的 session 数 |
| `hupall_matching_vars(vars: &Event, cause, hup_type) -> u32` | `switch_core_session_hupall_matching_vars_ans` | 返回挂断数;`vars` 是当作 key/value 容器的 `Event` |

要点:

- 四个函数都**不**返回 `switch_status_t`,无失败路径(`hupall_matching_var` 的 `Result`
  仅来自字符串 NUL 化失败)。core 内部持 session-manager 锁遍历全局 session 表,外部无需加锁。
- **`hupall_endpoint` 形参是 `&EndpointInterfaceRef`**(不是 `EndpointInterface`);二者都是
  公开类型,但该函数取 `Ref` 别名。
- `_ans` 后缀 = "带 answered 选择参数的版本",**不是**"只挂已应答的"。bindgen 不生成
  C 的 `#define` 别名,Rust 侧直接调 `_ans` 版本。

示例:

```rust
// 挂断所有 SIP/10.0.0.1 的腿
let n = fswtch::hupall_matching_var(
    "network_addr", "10.0.0.1",
    fswtch::Cause::NORMAL_CLEARING,
    fswtch::HupType::ANSWERED | fswtch::HupType::UNANSWERED,
)?;
```

---

## Patch D — IP/ACL 白名单(`NetworkList`)

`switch_network_list` 的 safe 封装,`acl.conf.xml` 背后的程序化接口。源码:`network_list.rs`。

### `NetworkList<'pool>`(借用 `Pool`)

```rust
pub struct NetworkList<'pool> { /* NonNull<switch_network_list_t> + & &'pool Pool */ }

impl<'pool> NetworkList<'pool> {
    pub fn new(name: impl AsRef<str>, default_allow: bool, pool: &'pool Pool) -> Result<Self>;
    pub fn add_cidr(&self, cidr: impl AsRef<str>, allow: bool, token: Option<&str>) -> Result<()>;
    pub fn add_host(&self, host: impl AsRef<str>, mask: impl AsRef<str>, allow: bool) -> Result<()>;
    pub fn validate_ipv4(&self, ip: Ipv4Addr) -> AclVerdict<'_>;
    pub fn validate_ipv6(&self, ip: Ipv6Addr) -> AclVerdict<'_>;
}
```

要点:

- **无 destroy 函数**:list 本体、所有 node、所有 token 字符串都挂在 `create` 时传入的
  `pool` 上,pool 销毁时一次性回收。所以 `NetworkList` 不做独立 RAII Drop,而是借 `'pool`
  把生命周期交给 borrow checker。
- `default_allow = true`:无规则命中时放行;`false`:拒绝。
- `validate_*` 语义 = 最长前缀匹配 + default 回退:遍历 node,找 `bits` 最大且 IP 落网段内的
  node,用其 `ok` 覆盖 default;一个都没中则返回 `default_allow`。
- `token` 给规则贴标签,validate 命中时经 out param 回传(`strdup` 进 pool,调用方传入的串
  调用后可释放)。IPv4 入参 `u32`(网络序),高层 API 接受 `std::net::Ipv4Addr`/`Ipv6Addr`。

### `AclVerdict<'a>`

```rust
pub struct AclVerdict<'a> { /* allowed: bool + token: Option<&'a CStr> */ }
impl<'a> AclVerdict<'a> {
    pub fn allowed(&self) -> bool;
    pub fn token(&self) -> Option<&'a CStr>;   // 借用 list(pool)存储
}
```

示例:

```rust
let list = fswtch::NetworkList::new("trusted", false, &pool)?;
list.add_cidr("10.0.0.0/8", true, Some("internal"))?;
let v = list.validate_ipv4("10.0.0.1".parse().unwrap());
assert!(v.allowed());
```

未封:`add_cidr_port_token` / `add_host_port_mask` / `_port_token` validate(端口级 ACL)。
需要时再补。

---

## Patch E — `core_db` 便利函数

源码:`core_db.rs`。`CoreDb` 在底层 prepared statement API 之上加了高频便利方法。

```rust
impl CoreDb {
    pub fn open(filename: &str) -> Result<Self>;            // sqlite3_open
    pub fn open_uri(filename: &str) -> Result<Self>;        // + SQLITE_OPEN_URI
    pub fn open_file(filename: impl AsRef<str>) -> Result<Self>;        // switch_core_db_open_file
    pub fn open_in_memory(uri: impl AsRef<str>) -> Result<Self>;        // switch_core_db_open_in_memory
    pub fn persistant_execute(&self, sql: &str, retries: u32) -> Result<()>;
    pub fn persistant_execute_trans(&self, sql: &str, retries: u32) -> Result<()>; // 包 BEGIN/COMMIT
    pub fn test_reactive(&self, test_sql: &str, drop_sql: &str, reactive_sql: &str) -> Result<()>;
    pub fn get_table(&self, sql: &str) -> Result<TableRows>;
    // + exec / prepare / errmsg / changes / last_insert_rowid
}
```

要点:

- `open_file` / `open_in_memory` 直接返回 `*mut switch_core_db_t`(非 out-param + status),
  失败返 NULL;作 `CoreDb` 的关联构造函数,复用现有 `Drop`(`switch_core_db_close`)。
- `persistant_execute` 反复执行 SQL 直到成功或耗尽 `retries`(处理 `SQLITE_BUSY`/`SQLITE_LOCKED`);
  `_trans` 版包事务。
- `test_reactive(test_sql, drop_sql, reactive_sql)`:"表不存在则建表"模式 —— 先跑 `test_sql`
  (如对表的 SELECT);失败则跑 `drop_sql`(`DROP TABLE IF EXISTS ...`)再跑 `reactive_sql`
  (`CREATE TABLE ...`)。
- `get_table` 走 sqlite3 `char***` 接口,返回 RAII guard `TableRows`(Drop 时
  `switch_core_db_free_table` 释放):

```rust
pub struct TableRows { /* ... */ }
impl TableRows {
    pub fn row_count(&self) -> usize;          // 不含表头行
    pub fn column_count(&self) -> usize;
    pub fn column_name(&self, idx: usize) -> Option<&str>;
    pub fn get(&self, row: usize, col: usize) -> Option<&str>;
}
```

### `cache_db_type()` + `CacheDbType`

无参全局函数 `switch_core_dbtype`,返运行时配置的后端(与具体连接无关):

```rust
pub enum CacheDbType { CoreDb, Odbc, DatabaseInterface, Unknown(u32) }
pub fn cache_db_type() -> CacheDbType;
```

(`CoreDb` = 0 bundled SQLite;`Odbc` = 1;`DatabaseInterface` = 2 可插拔 DB 接口。)

---

## Patch F — NAT 穿透(`nat_*`)

源码:`nat.rs`。FreeSWITCH NAT(UPnP / NAT-PMP)端口映射生命周期。re-export 时**全部加了
`nat_` 前缀**(避免顶层命名冲突):

| nat.rs 内 | `lib.rs` re-export |
|---|---|
| `init(pool, enable_mapping)` | `nat_init` |
| `late_init()` | `nat_late_init` |
| `is_initialized() -> bool` | `nat_is_initialized` |
| `add_mapping(port, proto, request_external, sticky) -> Result<Option<u16>>` | `nat_add_mapping` |
| `del_mapping(port, proto) -> Result<()>` | `nat_del_mapping` |
| `type_str() -> Option<String>` | `nat_type_str` |
| `republish()` / `reinit()` / `shutdown()` / `set_mapping(bool)` | 同名加 `nat_` 前缀 |

要点:

- `add_mapping(port, proto, request_external, sticky)`:`request_external` 是 out param
  (可 `None`),返回实际分配的公网端口。用前先 `nat_is_initialized()` 检查。
- **`type_str()` 返回 owned `String`**(`"upnp"`/`"pmp"`/`"n/a"`),包装 `switch_nat_get_type`
  (borrowed static)。
- **`status()` 未封装**:上游 `switch_nat_status` 返回 malloc'd `*mut c_char` 且未指明 free
  方式,有 double-free 风险,故首版未封;需要 NAT 状态串时用 `nat_type_str()`。

> **注意(已知缺口)**:`add_mapping` / `del_mapping` 的 `proto: NatIpProto` 参数所需
> 的 `NatIpProto` 枚举(`Udp` / `Tcp`,定义于 `nat.rs`)**当前未在 `lib.rs` 顶层 re-export**,
> 且 `mod nat;` 是私有模块,因此下游模块暂无法构造 `NatIpProto`,这两个函数目前无法从
> 下游完整调用。计划补 `pub use nat::NatIpProto;`(或 `pub mod nat;`)后再用。

---

## Patch G — callstate 字符串往返

`CallState`(`channel.rs`,`CCS_*`,`#[repr(transparent)]` newtype)的字符串往返 +
`Channel::set_callstate` / `Channel::presence`。源码:`channel.rs`。

```rust
// 自由函数(对齐 cause_to_str / str_to_cause)
pub fn str_to_callstate(name: impl AsRef<str>) -> Result<CallState>;
pub fn callstate_to_str(state: CallState) -> Option<&'static str>;

// Channel 方法
impl Channel {
    pub fn set_callstate(self, state: CallState);   // 仅更新 call-progress 标记 + 触发事件/日志
    pub fn presence(self, rpid: Option<&str>, status: Option<&str>, id: Option<&str>) -> Result<()>;
}
```

要点:

- `callstate` vs `channel state`:callstate 是通话级 call-progress(`CCS_*`);
  channel state 是通道级状态机(`CS_*`)。`set_callstate` 只更新标记 + 触发事件/日志,
  **不驱动 `CS_*` 状态机**(那是 `set_state` 的职责)。
- `perform_set_callstate` 参数顺序是 `(channel, callstate, file, func, line)`——callstate
  在 file/func/line **之前**,与 `perform_set_state` 的 `(channel, file, func, line, state)`
  顺序相反。封装内部已处理,业务侧无需关心。
- `presence` 触发 SIP presence 事件(PUBLISH/NOTIFY):`rpid` 是 RFC 3863 RPID 图标提示,
  `status` 人读状态文本,`id` presence 身份;均可 `None`(传 null)。

---

## 参考实现

- `crates/fswtch/src/core.rs`:`hupall` / `hupall_endpoint` / `hupall_matching_var(s)`。
- `crates/fswtch/src/status.rs`:`HupType`、`Cause`、`ChannelState`、`CallDirection`、`OriginateFlag`。
- `crates/fswtch/src/network_list.rs`:`NetworkList`、`AclVerdict`。
- `crates/fswtch/src/core_db.rs`:`CoreDb`、`Stmt`、`StmtRows`、`TableRows`、`CacheDbType`、`cache_db_type`。
- `crates/fswtch/src/nat.rs`:`nat_*` 函数、`NatIpProto`。
- `crates/fswtch/src/channel.rs`:`CallState`、`str_to_callstate`、`callstate_to_str`、`Channel::set_callstate`、`Channel::presence`。
- `crates/fswtch/src/lib.rs`:顶层 re-export。
