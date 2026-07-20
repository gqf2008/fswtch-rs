# FFI 封装参考:core 运行时计数 + `switch_api_execute`

> 状态:**已落地**。本文档是 `fswtch` 已发布 safe 封装的参考手册,供模块开发者查阅。
> 对应源码:`crates/fswtch/src/core.rs`、`crates/fswtch/src/console.rs`。

## 背景

FreeSWITCH 的若干 `switch_core_*` / `switch_api_execute` 函数早已被
`fswtch-sys` 收入(`crates/fswtch-sys/build.rs` 的 `.allowlist_function("switch_.*")`
自动覆盖 `switch_core_session_count` / `switch_core_uptime` /
`switch_core_sessions_per_second` / `switch_api_execute` /
`switch_console_stream_write` / `switch_console_stream_raw_write`),
但在 `fswtch` 层面曾经缺一层 safe 封装,逼得业务侧手写 `unsafe extern "C"`(其中
`switch_core_uptime` 一处还把 `switch_time_t` 误标成 `c_long`)。本组封装把这部分
unsafe 收回 `fswtch` 内部。

---

## 1. `core` 运行时计数器

源码:`crates/fswtch/src/core.rs`,在 `lib.rs` 顶层 re-export。三个无参、读
process-global 原子计数,与 `get_uuid` / `get_hostname` 同类。

| fswtch 函数 | 包装的 `switch_*` | 返回 | 语义 |
|---|---|---|---|
| `session_count()` | `switch_core_session_count` | `u32` | 当前 core 里的活跃 channel 数。线程安全(读原子计数)。 |
| `uptime()` | `switch_core_uptime` | `i64` | FreeSWITCH 进程运行时长。单位遵循上游 `switch_time_t` 语义(当前 FS 版本为秒)。 |
| `sessions_per_second(limit: u32)` | `switch_core_sessions_per_second` | `u32` | 读/设 SPS 限速。传 `0` 只读当前值不改;传非零值则设限并返回**旧值**。线程安全。 |

示例(模块状态 API,把计数写进流响应):

```rust
fn status_api(_cmd: Option<String>, _session: Option<fswtch::Session>, stream: Option<fswtch::ApiStream>) -> fswtch::Status {
    if let Some(s) = stream {
        let _ = fswtch::write_stream_response(
            &s,
            &format!(
                "sessions={}\nuptime={}s\nsps={}\n",
                fswtch::session_count(),
                fswtch::uptime(),
                fswtch::sessions_per_second(0),
            ),
        );
    }
    fswtch::Status::SUCCESS
}
```

类型说明:`switch_core_uptime()` 在 sys 层返回 `switch_time_t`(不是 `c_long`);
封装用 `as i64` 忠实返回,文档注明单位由上游 `switch_time_t` 语义决定,避免业务侧
再次误标类型。

---

## 2. `console::execute_api` —— `switch_api_execute` 的 safe 封装

源码:`crates/fswtch/src/console.rs`,re-export 为 `fswtch::execute_api`。

```rust
pub fn execute_api(
    cmd: impl AsRef<str>,
    arg: impl AsRef<str>,
    session: Option<&crate::Session>,
) -> Result<String>
```

要点:

- **cmd / arg 分离**,镜像 `fs_cli` 的 `cmd arg` 拆分。与 `fswtch::execute` 不同——后者
  把整条命令行交给 `switch_console_execute`,由 FS 内部 tokenize。部分 API 命令在名字与
  参数分离时行为不同;少数命令依赖一个 live session 附着。
- `session: Option<&Session>`:`None` 表示无 session 上下文(传 null 给 FFI);借用
  `Session`(非拥有句柄),调用期间有效。
- 内部构造一个私有 `switch_stream_handle_t`,复刻 `SWITCH_STANDARD_STREAM`(zeroed 结构 +
  malloc 的 1 KiB 缓冲 + 两个 console writer:`switch_console_stream_write` /
  `switch_console_stream_raw_write`)。执行命令后把累积文本拷出,再释放流缓冲(释放最终
  的 `stream.data`,它可能已被 writer `realloc`,不是初始 buffer)。
- `cmd` / `arg` 均不可含内嵌 NUL。
- 返回命令的文本输出(可能为空);流设置失败或 `switch_api_execute` 返回非 success 时走 `Err`。

### `execute` vs `execute_api`

| 场景 | 用 |
|---|---|
| 跑一条完整的 `fs_cli` 命令行,无 session 上下文 | `fswtch::execute(line)` |
| 需要 cmd/arg 分离(语义不同于整行),或需要一个 live session | `fswtch::execute_api(cmd, arg, session)` |

示例:

```rust
// 等价于 fs_cli -x "uuid_dump <uuid>"
let out = fswtch::execute_api("uuid_dump", uuid, None)?;
```

---

## 参考实现

- `crates/fswtch/src/core.rs`:`session_count` / `uptime` / `sessions_per_second`
  (同模块还有 `hupall*` 家族,见 [ffi-gap-wrappers-2.md](ffi-gap-wrappers-2.md))。
- `crates/fswtch/src/console.rs`:`execute` / `execute_api` / `complete` / `expand_alias`。
- `crates/fswtch/src/lib.rs`:顶层 re-export(`session_count`、`uptime`、
  `sessions_per_second`、`execute_api` 等)。
