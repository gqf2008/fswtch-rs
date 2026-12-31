//! Golden tests over the released `isocue-turn-adapt` models.
//!
//! Both model files live on Hugging Face and are not vendored here. Point
//! `FSWTCH_RS_TURN_MODEL` at `model_fp32.onnx` or `model_int8.onnx` to run these tests;
//! without it they skip (the rest of the suite needs no weights).
//!
//! The reference rows were produced with ONNX Runtime 1.32 (CPU provider, default
//! optimizations) from the same synthetic signal this file builds: 100 steps of 10 ms, the
//! user's side sounding on steps 10..50 and the partner's on steps 30..70, each side a
//! deterministic LCG pseudo-noise scaled to 0.3 / 0.25. The float32 model matches the
//! reference to within float rounding (the dense kernels sum in a different order from
//! ONNX Runtime's); the INT8 model matches to within its quantization noise — quantizing the
//! activations makes a rounding boundary flip now and then, and ONNX Runtime's fused INT8
//! kernels place those boundaries a little differently.

// The tables keep the reference readings at seven decimals; the trailing zeros are part of
// the reading, not a claim about float32 precision.
#![allow(clippy::excessive_precision)]

use std::sync::Arc;

use fswtch_rs_turn::{
    HEADS, HOP_SAMPLES, PCM_SAMPLES, TurnAdapt, TurnAdaptModel, TurnEvent, TurnPolicy, TurnProbs,
    TurnStep,
};

const GOLDEN_FP32: [[f32; 4]; 100] = [
    [0.6149048, 0.0618521, 0.6637727, 0.0480039],
    [0.5535723, 0.0719059, 0.5560552, 0.0319837],
    [0.5403918, 0.0836111, 0.6523641, 0.0446762],
    [0.5534143, 0.1306357, 0.5864906, 0.0339054],
    [0.6202779, 0.3632715, 0.4122902, 0.0194282],
    [0.6042479, 0.3619771, 0.3142905, 0.0128388],
    [0.6016892, 0.3695987, 0.3904986, 0.0196112],
    [0.5926080, 0.3642008, 0.3362533, 0.0154285],
    [0.6111045, 0.3139207, 0.2589505, 0.0137505],
    [0.6028461, 0.3141249, 0.2135270, 0.0102404],
    [0.5768596, 0.2515518, 0.7523054, 0.0003900],
    [0.5935808, 0.2638494, 0.6925626, 0.0001537],
    [0.6233298, 0.2490520, 0.6204586, 0.0001436],
    [0.6459938, 0.2463059, 0.6597902, 0.0000989],
    [0.5976259, 0.2107287, 0.6942374, 0.0001538],
    [0.5992623, 0.1997188, 0.7381750, 0.0001615],
    [0.5932887, 0.2061063, 0.7255408, 0.0002688],
    [0.5659218, 0.1758424, 0.7464923, 0.0002777],
    [0.5211120, 0.1367156, 0.8173591, 0.0002280],
    [0.4974608, 0.1138219, 0.8008025, 0.0001650],
    [0.4781675, 0.0732442, 0.7409416, 0.0000582],
    [0.4534196, 0.0578536, 0.7033080, 0.0000510],
    [0.5102970, 0.0831125, 0.8125602, 0.0000372],
    [0.5068189, 0.0775356, 0.8555580, 0.0000304],
    [0.3733673, 0.0082738, 0.7869247, 0.0000396],
    [0.3641560, 0.0055639, 0.7934893, 0.0000306],
    [0.3730867, 0.0042576, 0.7730950, 0.0000426],
    [0.3896233, 0.0044706, 0.8044839, 0.0000476],
    [0.4392957, 0.0078782, 0.7770309, 0.0000441],
    [0.4529285, 0.0081170, 0.8129739, 0.0000328],
    [0.5356715, 0.0405271, 0.8677508, 0.2756495],
    [0.5363606, 0.0409009, 0.9550180, 0.1138975],
    [0.5690103, 0.0468030, 0.9485459, 0.0888101],
    [0.5698658, 0.0246355, 0.9245667, 0.1189187],
    [0.5734880, 0.0202734, 0.8566968, 0.2978449],
    [0.5845658, 0.0253543, 0.9041001, 0.2254295],
    [0.6096052, 0.0346961, 0.8904946, 0.2833135],
    [0.6094741, 0.0296890, 0.9393713, 0.2510853],
    [0.6166594, 0.0370345, 0.9764261, 0.2482836],
    [0.6288697, 0.0468236, 0.9826705, 0.2573264],
    [0.6324031, 0.0578384, 0.9862219, 0.2712004],
    [0.6459315, 0.0597567, 0.9830272, 0.3902196],
    [0.6581887, 0.0612607, 0.9338410, 0.2143065],
    [0.6723785, 0.0755241, 0.9662344, 0.3262458],
    [0.6702331, 0.0867442, 0.9807908, 0.3409129],
    [0.6653559, 0.0903657, 0.9852780, 0.3997337],
    [0.6679139, 0.0990839, 0.9739922, 0.4062406],
    [0.6714799, 0.0956610, 0.9863937, 0.2821268],
    [0.7016908, 0.1174758, 0.9877123, 0.2870077],
    [0.7031825, 0.1219929, 0.9877501, 0.3472105],
    [0.7260233, 0.1534254, 0.9791905, 0.4302663],
    [0.7583362, 0.1967463, 0.6464616, 0.4771492],
    [0.7707210, 0.2276824, 0.1347376, 0.5826122],
    [0.7977067, 0.3022794, 0.2306198, 0.6907295],
    [0.8041301, 0.3497556, 0.3878928, 0.7650272],
    [0.8273643, 0.4558878, 0.2355013, 0.7911443],
    [0.8313481, 0.4626653, 0.1293567, 0.8237270],
    [0.8421649, 0.5152476, 0.1032100, 0.8607600],
    [0.8536181, 0.5926067, 0.1077647, 0.8960975],
    [0.8538258, 0.5465369, 0.0576006, 0.8773986],
    [0.8558737, 0.5280161, 0.0127805, 0.9071389],
    [0.8671674, 0.6748435, 0.0100827, 0.9300880],
    [0.8558625, 0.6007650, 0.0172036, 0.8729462],
    [0.8658279, 0.6964763, 0.0069864, 0.9120200],
    [0.8682517, 0.7004435, 0.0032409, 0.9307815],
    [0.8693788, 0.6562203, 0.0033341, 0.9210100],
    [0.8641957, 0.6077636, 0.0033973, 0.9359778],
    [0.8578719, 0.5207369, 0.0040486, 0.9256260],
    [0.8656417, 0.6333592, 0.0023282, 0.9401721],
    [0.8673492, 0.6530399, 0.0021194, 0.9396515],
    [0.8609565, 0.6058669, 0.0020834, 0.9216917],
    [0.8513423, 0.5133846, 0.0024899, 0.8783547],
    [0.8120497, 0.3234718, 0.1061835, 0.0463281],
    [0.8135380, 0.3468478, 0.0877261, 0.0425513],
    [0.8203448, 0.4119635, 0.0457505, 0.0390358],
    [0.8219455, 0.4489333, 0.0699880, 0.0243365],
    [0.8284136, 0.5057771, 0.0902777, 0.0317911],
    [0.8279784, 0.5185543, 0.0651603, 0.0293975],
    [0.8287238, 0.5364642, 0.0318160, 0.0260324],
    [0.8240707, 0.4952308, 0.0318551, 0.0347591],
    [0.8490210, 0.6213151, 0.0537916, 0.0144978],
    [0.8508434, 0.6496943, 0.0558411, 0.0194708],
    [0.8516167, 0.6740753, 0.0643959, 0.0169855],
    [0.8541418, 0.6756372, 0.0815871, 0.0171251],
    [0.8586257, 0.6826206, 0.0683047, 0.0098175],
    [0.8594228, 0.7013991, 0.0561657, 0.0072827],
    [0.8627888, 0.7220168, 0.0539133, 0.0058885],
    [0.8662016, 0.7230746, 0.0444217, 0.0058696],
    [0.8764952, 0.7730492, 0.0513920, 0.0062293],
    [0.8755960, 0.7826310, 0.0427321, 0.0054329],
    [0.8762800, 0.7787073, 0.0417933, 0.0055662],
    [0.8773633, 0.7786974, 0.0417363, 0.0049906],
    [0.8756897, 0.7488822, 0.0638036, 0.0041539],
    [0.8773513, 0.7545282, 0.0631487, 0.0042254],
    [0.8792439, 0.7517381, 0.0535928, 0.0039675],
    [0.8808383, 0.7798189, 0.0538744, 0.0036186],
    [0.8770824, 0.7053396, 0.0526473, 0.0035977],
    [0.8751868, 0.6699720, 0.0553272, 0.0029330],
    [0.8718182, 0.6247907, 0.0550040, 0.0025582],
    [0.8665515, 0.5713626, 0.0462854, 0.0027552],
];

const GOLDEN_INT8: [[f32; 4]; 100] = [
    [0.6119007, 0.0624405, 0.6546007, 0.0481911],
    [0.5513250, 0.0720512, 0.5453802, 0.0323348],
    [0.5393225, 0.0856436, 0.6456168, 0.0440266],
    [0.5498372, 0.1280802, 0.5784447, 0.0342073],
    [0.6153088, 0.3548048, 0.3963564, 0.0183260],
    [0.5995131, 0.3577786, 0.3054869, 0.0125508],
    [0.5989422, 0.3665794, 0.3961561, 0.0207461],
    [0.5893515, 0.3579627, 0.3310917, 0.0153444],
    [0.6087622, 0.3118775, 0.2521699, 0.0138175],
    [0.6010042, 0.3194500, 0.2126546, 0.0104278],
    [0.5745708, 0.2513626, 0.7449952, 0.0003909],
    [0.5905368, 0.2642822, 0.7035693, 0.0001633],
    [0.6231151, 0.2502096, 0.6230711, 0.0001421],
    [0.6420362, 0.2436990, 0.6687897, 0.0000968],
    [0.5962002, 0.2103257, 0.7015156, 0.0001560],
    [0.5969799, 0.1986852, 0.7421573, 0.0001665],
    [0.5916498, 0.2057557, 0.7267964, 0.0002754],
    [0.5604021, 0.1713463, 0.7509545, 0.0002764],
    [0.5186490, 0.1353178, 0.8179612, 0.0002323],
    [0.4913705, 0.1115953, 0.8073497, 0.0001644],
    [0.4775105, 0.0732920, 0.7564681, 0.0000621],
    [0.4506822, 0.0575549, 0.7071267, 0.0000564],
    [0.5102913, 0.0843290, 0.8193905, 0.0000398],
    [0.5052569, 0.0770947, 0.8620625, 0.0000333],
    [0.3716418, 0.0084537, 0.7938623, 0.0000417],
    [0.3607960, 0.0054619, 0.8039137, 0.0000341],
    [0.3702765, 0.0042308, 0.7870902, 0.0000467],
    [0.3886834, 0.0044582, 0.8200581, 0.0000485],
    [0.4374439, 0.0078659, 0.7954392, 0.0000468],
    [0.4527216, 0.0079947, 0.8248411, 0.0000344],
    [0.5342802, 0.0403269, 0.8701301, 0.2639191],
    [0.5352341, 0.0405554, 0.9564474, 0.1124836],
    [0.5696440, 0.0472001, 0.9504116, 0.0895292],
    [0.5694734, 0.0241303, 0.9263408, 0.1239617],
    [0.5725095, 0.0197641, 0.8602611, 0.3135141],
    [0.5810875, 0.0241717, 0.9066914, 0.2354234],
    [0.6094122, 0.0338408, 0.8890582, 0.2918613],
    [0.6068005, 0.0278580, 0.9391376, 0.2620778],
    [0.6161404, 0.0361989, 0.9767450, 0.2614905],
    [0.6295550, 0.0464178, 0.9828117, 0.2731614],
    [0.6291349, 0.0534599, 0.9862909, 0.2790553],
    [0.6435612, 0.0577744, 0.9834312, 0.4107984],
    [0.6577003, 0.0592408, 0.9334413, 0.2293215],
    [0.6735673, 0.0736272, 0.9662653, 0.3445273],
    [0.6697850, 0.0840699, 0.9809897, 0.3629563],
    [0.6651192, 0.0858421, 0.9852529, 0.4182318],
    [0.6697766, 0.0975766, 0.9742398, 0.4403291],
    [0.6730018, 0.0928196, 0.9866748, 0.3111224],
    [0.7011699, 0.1117390, 0.9874842, 0.3164587],
    [0.7031425, 0.1189016, 0.9875667, 0.3763264],
    [0.7251236, 0.1478077, 0.9802325, 0.4479249],
    [0.7570764, 0.1910689, 0.6466354, 0.4972984],
    [0.7686316, 0.2156591, 0.1293990, 0.5911382],
    [0.7916260, 0.2807541, 0.2193581, 0.6885028],
    [0.8012556, 0.3366124, 0.3735397, 0.7650877],
    [0.8252693, 0.4403126, 0.2294649, 0.7904665],
    [0.8291777, 0.4431996, 0.1274204, 0.8204725],
    [0.8388081, 0.4961240, 0.1038575, 0.8551254],
    [0.8515444, 0.5735731, 0.1099381, 0.8919198],
    [0.8511136, 0.5296471, 0.0580756, 0.8806631],
    [0.8532146, 0.5110361, 0.0129940, 0.9032977],
    [0.8663028, 0.6598946, 0.0104094, 0.9282841],
    [0.8540158, 0.5869498, 0.0178010, 0.8695878],
    [0.8647490, 0.6811096, 0.0073431, 0.9117469],
    [0.8677465, 0.6875060, 0.0033284, 0.9313315],
    [0.8683948, 0.6438630, 0.0034653, 0.9219031],
    [0.8629583, 0.6000856, 0.0035521, 0.9367400],
    [0.8553693, 0.5029303, 0.0041708, 0.9277042],
    [0.8647777, 0.6244336, 0.0024761, 0.9420130],
    [0.8671783, 0.6468298, 0.0021402, 0.9420162],
    [0.8581980, 0.5850155, 0.0022116, 0.9236838],
    [0.8501273, 0.5083331, 0.0026901, 0.8806714],
    [0.8092535, 0.3125406, 0.1014315, 0.0459917],
    [0.8104688, 0.3358602, 0.0913755, 0.0390936],
    [0.8173488, 0.4029526, 0.0424330, 0.0385903],
    [0.8188603, 0.4338434, 0.0706909, 0.0235840],
    [0.8253647, 0.4964090, 0.0853179, 0.0308270],
    [0.8266196, 0.5153415, 0.0643837, 0.0294753],
    [0.8269576, 0.5246218, 0.0298666, 0.0273322],
    [0.8218403, 0.4860440, 0.0318365, 0.0347454],
    [0.8490254, 0.6189537, 0.0534764, 0.0148322],
    [0.8515681, 0.6460646, 0.0591205, 0.0190456],
    [0.8515190, 0.6718318, 0.0637166, 0.0174176],
    [0.8545008, 0.6807840, 0.0869068, 0.0178923],
    [0.8584616, 0.6750103, 0.0700843, 0.0104418],
    [0.8598224, 0.6988863, 0.0590808, 0.0076391],
    [0.8630254, 0.7165083, 0.0571710, 0.0060261],
    [0.8666474, 0.7157426, 0.0452752, 0.0058319],
    [0.8773960, 0.7700980, 0.0530401, 0.0062803],
    [0.8764076, 0.7786031, 0.0451755, 0.0053987],
    [0.8775128, 0.7732555, 0.0419839, 0.0055732],
    [0.8785909, 0.7710898, 0.0430107, 0.0050417],
    [0.8768786, 0.7449583, 0.0649342, 0.0044191],
    [0.8779092, 0.7475083, 0.0644349, 0.0043886],
    [0.8797031, 0.7496605, 0.0531881, 0.0042034],
    [0.8816752, 0.7774964, 0.0545943, 0.0037577],
    [0.8767695, 0.7019618, 0.0510549, 0.0037712],
    [0.8757883, 0.6670920, 0.0561697, 0.0030712],
    [0.8718074, 0.6221302, 0.0557602, 0.0026045],
    [0.8656605, 0.5682821, 0.0477087, 0.0029711],
];

/// Deterministic pseudo-noise on one side (an LCG, exactly reproducible across languages).
fn side(n: usize, seed: u64, amp: f64) -> Vec<f32> {
    let mut st = seed;
    (0..n)
        .map(|_| {
            st = (st * 1_103_515_245 + 12_345) & 0x7FFF_FFFF;
            let v = ((st >> 16) as f64 - 16_384.0) / 16_384.0;
            (v * amp) as f32
        })
        .collect()
}

/// `steps` hops of audio: the user on steps 10..50, the partner on 30..70.
fn signal(steps: usize) -> (Vec<f32>, Vec<f32>) {
    let n = steps * HOP_SAMPLES;
    let mut user = vec![0.0f32; n];
    let mut partner = vec![0.0f32; n];
    let u0 = (10 * HOP_SAMPLES).min(n);
    let u1 = (50 * HOP_SAMPLES).min(n);
    user[u0..u1].copy_from_slice(&side(u1 - u0, 12_345, 0.3));
    let p0 = (30 * HOP_SAMPLES).min(n);
    let p1 = (70 * HOP_SAMPLES).min(n);
    partner[p0..p1].copy_from_slice(&side(p1 - p0, 67_890, 0.25));
    (user, partner)
}

/// The model `FSWTCH_RS_TURN_MODEL` names, or `None` (the test skips) when it is unset.
fn model_from_env() -> Option<Arc<TurnAdaptModel>> {
    let Some(path) = std::env::var_os("FSWTCH_RS_TURN_MODEL") else {
        eprintln!(
            "FSWTCH_RS_TURN_MODEL is not set: skipping (set it to model_fp32.onnx or model_int8.onnx)"
        );
        return None;
    };
    Some(Arc::new(
        TurnAdaptModel::from_file(&path).expect("load the model named by FSWTCH_RS_TURN_MODEL"),
    ))
}

#[test]
fn golden_rows_match_onnx_runtime() {
    let Some(model) = model_from_env() else {
        return;
    };
    let quantized = model.is_quantized();
    let (user, partner) = signal(GOLDEN_FP32.len());
    let mut turns = TurnAdapt::new(model.clone());
    let rows = turns.push(&user, &partner).expect("push audio");
    assert_eq!(rows.len(), GOLDEN_FP32.len());
    let (want, tol) = if quantized {
        (&GOLDEN_INT8[..], 2e-2)
    } else {
        (&GOLDEN_FP32[..], 2e-6)
    };
    for (i, (row, want)) in rows.iter().zip(want).enumerate() {
        assert_eq!(row.step_idx, i as u64 + 1);
        assert_eq!(row.pts_us(), (i as u64 + 1) * 10_000);
        for (h, (got, want)) in row.probs.as_array().iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() <= tol,
                "step {} head {} ({}): got {got}, reference {want}",
                row.step_idx,
                h,
                HEADS[h]
            );
        }
    }
    assert!((0.0..=1.0).contains(&rows[0].probs.take_floor));
    assert_eq!(
        rows[0].probs.get("take_floor"),
        Some(rows[0].probs.take_floor)
    );
    assert_eq!(rows[0].probs.get("nope"), None);

    // The same stream driven through the policy helper: the float32 rows give the SDK's two
    // decisions; the INT8 rows sit close enough to the 0.5 threshold at step 72 that a
    // quantization wiggle can drop the backchannel hold, so only the first is asserted there.
    let (user, partner) = signal(GOLDEN_FP32.len());
    let mut turns = TurnAdapt::new(model);
    let mut policy = TurnPolicy::default();
    let decisions = turns
        .push_with_policy(&mut policy, &user, &partner)
        .expect("push with policy");
    assert_eq!(decisions[0].step_idx, 15);
    assert_eq!(decisions[0].event, TurnEvent::Wait);
    if !quantized {
        assert_eq!(decisions.len(), 2);
        assert_eq!(decisions[1].step_idx, 72);
        assert_eq!(decisions[1].event, TurnEvent::BackchannelHold);
    }
}

#[test]
fn any_framing_gives_the_same_rows() {
    let Some(model) = model_from_env() else {
        return;
    };
    let steps = 60;
    let (user, partner) = signal(steps);
    let mut whole = TurnAdapt::new(model.clone());
    let want = whole.push(&user, &partner).expect("one push");

    // 320-sample (20 ms, FreeSWITCH frame) pushes: two 10 ms steps each.
    let mut framed = TurnAdapt::new(model.clone());
    let mut got = Vec::new();
    for (u, p) in user.chunks(PCM_SAMPLES).zip(partner.chunks(PCM_SAMPLES)) {
        let rows = framed.push(u, p).expect("framed push");
        assert_eq!(rows.len(), 2);
        got.extend(rows);
    }
    assert_eq!(got, want);

    // Ragged pushes that split hops in the middle.
    let mut ragged = TurnAdapt::new(model);
    let mut got = Vec::new();
    for (u, p) in user.chunks(97).zip(partner.chunks(97)) {
        got.extend(ragged.push(u, p).expect("ragged push"));
    }
    assert_eq!(got, want);
}

#[test]
fn reset_starts_the_same_stream_over_with_the_step_counter() {
    let Some(model) = model_from_env() else {
        return;
    };
    let (user, partner) = signal(40);
    let mut turns = TurnAdapt::new(model);
    let first = turns.push(&user, &partner).expect("first run");
    assert_eq!(turns.step_idx(), 40);
    // Leave a partial hop in both pending buffers.
    assert!(
        turns
            .push(&[0.1; 50], &[0.2; 50])
            .expect("partial hop")
            .is_empty()
    );
    // A failed step (non-finite audio) closes the stream and leaves samples pending.
    assert!(
        turns
            .push(&[f32::NAN; HOP_SAMPLES], &[0.0; HOP_SAMPLES])
            .is_err()
    );
    assert!(turns.is_closed());
    turns.reset();
    assert_eq!(turns.step_idx(), 0);
    assert!(!turns.is_closed());
    let second = turns.push(&user, &partner).expect("second run");
    assert_eq!(
        first, second,
        "reset() must clear state, pending audio and the closed flag"
    );
}

#[test]
fn partner_audio_waits_for_the_users_clock() {
    let Some(model) = model_from_env() else {
        return;
    };
    // Non-zero audio on both sides (signal(10)'s samples are all zero: sound starts at step 10).
    let n = 2 * HOP_SAMPLES;
    let user = side(n, 12_345, 0.3);
    let partner = side(n, 67_890, 0.25);
    let mut whole = TurnAdapt::new(model.clone());
    let want = whole.push(&user, &partner).expect("both sides");
    // A 160-sample user hop alone is a step (silence stands in for the partner).
    let mut user_only = TurnAdapt::new(model.clone());
    assert_eq!(
        user_only
            .push(&user[..HOP_SAMPLES], &[])
            .expect("user hop")
            .len(),
        1
    );

    let mut turns = TurnAdapt::new(model);
    // Partner audio alone completes no step: the user's audio is the clock.
    assert!(turns.push(&[], &partner).expect("partner alone").is_empty());
    // The user's audio of the same time then completes both steps.
    let got = turns.push(&user, &[]).expect("user alone");
    assert_eq!(got, want);
}

#[test]
fn partner_audio_arriving_late_is_preceded_by_silence() {
    let Some(model) = model_from_env() else {
        return;
    };
    let n = 2 * HOP_SAMPLES;
    let user = side(n, 12_345, 0.3);
    let partner = side(n, 67_890, 0.25);

    // The first 100 user samples are pushed alone; the partner's audio for that stretch
    // arrives only with the next push. Silence must stand in for that stretch, not shift
    // the later partner audio early against the user.
    let mut late = TurnAdapt::new(model.clone());
    let mut got = Vec::new();
    got.extend(late.push(&user[..100], &[]).expect("user alone"));
    got.extend(
        late.push(&user[100..200], &partner[100..200])
            .expect("late partner"),
    );
    got.extend(late.push(&user[200..], &partner[200..]).expect("rest"));

    // The same stream with that silence in place, pushed in one piece.
    let mut partner_aligned = vec![0.0f32; 100];
    partner_aligned.extend_from_slice(&partner[100..]);
    let want = TurnAdapt::new(model)
        .push(&user, &partner_aligned)
        .expect("aligned");
    assert_eq!(got, want);
}

#[test]
fn stereo_push_deinterleaves_user_and_partner() {
    let Some(model) = model_from_env() else {
        return;
    };
    let (user, partner) = signal(12);
    let mut stereo = Vec::with_capacity(PCM_SAMPLES * 12);
    for i in 0..user.len() {
        stereo.push(user[i]);
        stereo.push(partner[i]);
    }
    let mut split = TurnAdapt::new(model.clone());
    let want = split.push(&user, &partner).expect("separate sides");
    let mut turns = TurnAdapt::new(model);
    assert_eq!(turns.push_stereo(&stereo).expect("interleaved"), want);
    // Whole frames only: a dangling sample is refused, and the stream stays usable.
    assert!(turns.push_stereo(&stereo[..1]).is_err());
    assert!(!turns.is_closed());
}

#[test]
fn policy_replays_the_golden_rows_like_the_sdk() {
    // No model needed: the rows are the float32 golden table. The Python SDK's TurnPolicy
    // on the same 100 rows says wait at step 15 and backchannel_hold at step 72.
    let rows: Vec<TurnStep> = GOLDEN_FP32
        .iter()
        .enumerate()
        .map(|(i, p)| TurnStep {
            step_idx: i as u64 + 1,
            probs: TurnProbs::from_array(*p),
        })
        .collect();
    let mut policy = TurnPolicy::default();
    let ds = policy.push(&rows);
    assert_eq!(
        ds.iter()
            .map(|d| (d.step_idx, d.event, d.pause_us, d.pts_us))
            .collect::<Vec<_>>(),
        vec![
            (15, TurnEvent::Wait, 0, 150_000),
            (72, TurnEvent::BackchannelHold, 200_000, 720_000)
        ]
    );
    // The decision reports the row's own probabilities.
    assert_eq!(ds[1].take_floor, rows[71].probs.take_floor);
    assert_eq!(ds[1].floor_elsewhere, rows[71].probs.floor_elsewhere);
}

#[test]
fn one_model_serves_many_independent_streams() {
    let Some(model) = model_from_env() else {
        return;
    };
    let path = std::env::var_os("FSWTCH_RS_TURN_MODEL").expect("set by model_from_env");
    let steps = 40;
    let (user_a, partner_a) = signal(steps);
    // A second conversation with different audio.
    let (ub, pb) = signal(steps);
    let user_b: Vec<f32> = ub.iter().map(|x| x * 0.5 + 0.01).collect();
    let partner_b: Vec<f32> = pb.iter().map(|x| -x).collect();

    // One loaded model, two streams, their pushes interleaved hop by hop.
    let mut a = TurnAdapt::new(model.clone());
    let mut b = TurnAdapt::new(model.clone());
    let mut rows_a = Vec::new();
    let mut rows_b = Vec::new();
    for s in 0..steps {
        let r = s * HOP_SAMPLES..(s + 1) * HOP_SAMPLES;
        rows_a.extend(a.push(&user_a[r.clone()], &partner_a[r.clone()]).unwrap());
        rows_b.extend(b.push(&user_b[r.clone()], &partner_b[r]).unwrap());
    }
    // Run each conversation alone, on a model of its own: the same rows, bit for bit.
    let mut solo_a = TurnAdapt::new(Arc::new(TurnAdaptModel::from_file(&path).unwrap()));
    let mut solo_b = TurnAdapt::new(Arc::new(TurnAdaptModel::from_file(&path).unwrap()));
    assert_eq!(solo_a.push(&user_a, &partner_a).unwrap(), rows_a);
    assert_eq!(solo_b.push(&user_b, &partner_b).unwrap(), rows_b);
    assert_ne!(rows_a, rows_b, "the two conversations differ");

    // A stream also runs on another thread while the model is shared.
    let shared = model.clone();
    let (ub, pb) = (user_b.clone(), partner_b.clone());
    let handle = std::thread::spawn(move || {
        let mut t = TurnAdapt::new(shared);
        t.push(&ub, &pb).unwrap()
    });
    assert_eq!(handle.join().unwrap(), rows_b);
}

#[test]
fn live_push_matches_the_sdk() {
    let Some(model) = model_from_env() else {
        return;
    };
    if model.is_quantized() {
        eprintln!("the live reference was recorded with the float32 model: skipping on INT8");
        return;
    }
    // (dt_ms, user_samples, partner_samples): a scripted call on a fake clock, the same one
    // the reference rows were recorded with: the Isocue SDK's
    // `TurnAdapt.push(user, partner, live=True)` with its `_now_us` patched to the script.
    // The user goes missing (silence stands in), the partner falls behind, then runs ahead
    // of the user's clock (it skips forward), and the user goes missing once more.
    const PUSHES: [(u64, usize, usize); 29] = [
        (0, 160, 160),
        (10, 160, 160),
        (10, 160, 160),
        (10, 0, 160),
        (10, 0, 160),
        (280, 0, 160),
        (10, 160, 160),
        (10, 160, 0),
        (10, 160, 0),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 160, 480),
        (10, 0, 160),
        (10, 0, 160),
        (230, 0, 160),
        (10, 160, 160),
    ];
    // [step_idx, take_floor, floor_elsewhere, user_speech, partner_speech] (the SDK rounds
    // rows to four decimals).
    const WANT: [[f64; 5]; 23] = [
        [1.0, 0.5582, 0.0529, 0.8839, 0.3517],
        [2.0, 0.5891, 0.0694, 0.8718, 0.1989],
        [3.0, 0.6336, 0.0595, 0.9592, 0.1914],
        [4.0, 0.6963, 0.1146, 0.9649, 0.2502],
        [5.0, 0.725, 0.1212, 0.9581, 0.4523],
        [6.0, 0.7473, 0.1785, 0.9351, 0.4411],
        [7.0, 0.7741, 0.2439, 0.9462, 0.5045],
        [8.0, 0.8066, 0.314, 0.9327, 0.4457],
        [9.0, 0.7919, 0.3475, 0.8854, 0.354],
        [10.0, 0.8099, 0.3808, 0.8564, 0.4214],
        [11.0, 0.8305, 0.5023, 0.9151, 0.5344],
        [12.0, 0.8409, 0.528, 0.9347, 0.6462],
        [13.0, 0.8322, 0.5135, 0.7869, 0.3575],
        [14.0, 0.8227, 0.5529, 0.8508, 0.4413],
        [15.0, 0.8381, 0.5558, 0.8855, 0.6112],
        [16.0, 0.8544, 0.5921, 0.9338, 0.654],
        [17.0, 0.853, 0.5949, 0.7398, 0.5746],
        [18.0, 0.8469, 0.5811, 0.781, 0.4408],
        [19.0, 0.8615, 0.5082, 0.8836, 0.6419],
        [20.0, 0.8605, 0.487, 0.9475, 0.7118],
        [21.0, 0.8556, 0.4737, 0.8727, 0.5089],
        [22.0, 0.8407, 0.4587, 0.9276, 0.677],
        [23.0, 0.8534, 0.4675, 0.9594, 0.7902],
    ];
    let n_user: usize = PUSHES.iter().map(|p| p.1).sum();
    let n_partner: usize = PUSHES.iter().map(|p| p.2).sum();
    let user_all = side(n_user, 12_345, 0.3);
    let partner_all = side(n_partner, 67_890, 0.25);
    let mut turns = TurnAdapt::new(model);
    let (mut ui, mut pi) = (0usize, 0usize);
    let mut now_us = 0u64;
    let mut rows: Vec<TurnStep> = Vec::new();
    for &(dt_ms, nu, np) in &PUSHES {
        now_us += dt_ms * 1000;
        let u = &user_all[ui..ui + nu];
        ui += nu;
        let p = &partner_all[pi..pi + np];
        pi += np;
        rows.extend(turns.push_live(u, p, now_us).expect("live push"));
    }
    assert_eq!(rows.len(), WANT.len(), "step count differs from the SDK");
    for (row, want) in rows.iter().zip(&WANT) {
        assert_eq!(row.step_idx as f64, want[0]);
        for (h, (got, w)) in row.probs.as_array().iter().zip(&want[1..]).enumerate() {
            assert!(
                (*got as f64 - w).abs() <= 2e-4,
                "step {} head {}: got {got}, SDK says {w}",
                row.step_idx,
                HEADS[h]
            );
        }
    }
}

#[test]
fn cut_partner_forgets_waiting_partner_audio() {
    let Some(model) = model_from_env() else {
        return;
    };
    let (user, _) = signal(4);
    let user2 = &user[..2 * HOP_SAMPLES];
    let noise: Vec<f32> = (0..4 * HOP_SAMPLES)
        .map(|i| (i as f32 * 0.02).sin() * 0.4)
        .collect();

    // Partner audio pushed four hops ahead, then cut back to the user's clock (nothing of
    // the user is buffered yet): from there the stream hears silence for the partner.
    let mut cut = TurnAdapt::new(model.clone());
    assert!(cut.push(&[], &noise).unwrap().is_empty());
    cut.cut_partner();
    let got = cut.push(user2, &[]).unwrap();

    // The same as a stream that never heard the partner.
    let mut fresh = TurnAdapt::new(model.clone());
    assert_eq!(got, fresh.push(user2, &[]).unwrap());

    // And different from one that kept the waiting partner audio.
    let mut kept = TurnAdapt::new(model);
    assert!(kept.push(&[], &noise).unwrap().is_empty());
    let with_partner = kept.push(user2, &[]).unwrap();
    assert_ne!(
        got, with_partner,
        "cut_partner must drop the waiting partner audio"
    );
}

#[test]
fn push_resampled_is_chunk_invariant_and_downmixes() {
    let Some(model) = model_from_env() else {
        return;
    };
    // 48 kHz stereo per side: a 160 ms signal (7680 frames -> 2560 samples at 16 kHz).
    let frames = 7_680;
    let mono_user: Vec<f32> = (0..frames).map(|i| (i as f32 * 0.01).sin() * 0.3).collect();
    let mono_partner: Vec<f32> = (0..frames).map(|i| (i as f32 * 0.03).cos() * 0.2).collect();
    // Two equal channels: the average is the mono signal, bit for bit.
    let stereo = |m: &[f32]| -> Vec<f32> {
        let mut v = Vec::with_capacity(m.len() * 2);
        for &x in m {
            v.push(x);
            v.push(x);
        }
        v
    };
    let (u_st, p_st) = (stereo(&mono_user), stereo(&mono_partner));

    let mut whole = TurnAdapt::new(model.clone());
    let want = whole
        .push_resampled(&u_st, &p_st, 48_000, 2)
        .expect("one push at 48 kHz stereo");
    assert_eq!(want.len(), 16, "160 ms at 10 ms per step");

    // Ragged chunks of whole stereo frames: the stateful resampler keeps its history, so
    // the rows are the same.
    let mut chunked = TurnAdapt::new(model.clone());
    let mut got = Vec::new();
    for (u, p) in u_st.chunks(2_002).zip(p_st.chunks(2_002)) {
        got.extend(chunked.push_resampled(u, p, 48_000, 2).unwrap());
    }
    assert_eq!(got, want);

    // At 16 kHz the downmix is a plain average: the stereo signal equals the mono push.
    let mono16: Vec<f32> = (0..4 * HOP_SAMPLES)
        .map(|i| (i as f32 * 0.05).sin() * 0.3)
        .collect();
    let st = stereo(&mono16);
    let mut via_stereo = TurnAdapt::new(model.clone());
    let got = via_stereo.push_resampled(&st, &st, 16_000, 2).unwrap();
    let mut via_mono = TurnAdapt::new(model);
    assert_eq!(got, via_mono.push(&mono16, &mono16).unwrap());

    // Misaligned input (not a whole number of frames) is refused before anything changes.
    let mut bad = TurnAdapt::new(model_from_env().expect("model is set"));
    assert!(bad.push_resampled(&[0.0; 3], &[], 16_000, 2).is_err());
    assert!(bad.push_resampled(&[], &[], 0, 1).is_err());
}

#[test]
fn policy_tracks_several_streams_in_one_policy() {
    let rows_a: Vec<TurnStep> = GOLDEN_FP32
        .iter()
        .enumerate()
        .map(|(i, p)| TurnStep {
            step_idx: i as u64 + 1,
            probs: TurnProbs::from_array(*p),
        })
        .collect();
    let rows_b: Vec<TurnStep> = GOLDEN_FP32
        .iter()
        .enumerate()
        .map(|(i, _)| TurnStep {
            step_idx: i as u64 + 1,
            probs: TurnProbs::default(),
        })
        .collect();
    let mut shared = TurnPolicy::default();
    let (mut got_a, mut got_b) = (Vec::new(), Vec::new());
    for (a, b) in rows_a.chunks(10).zip(rows_b.chunks(10)) {
        got_a.extend(shared.push_track(7, a));
        got_b.extend(shared.push_track(9, b));
    }
    let mut solo_a = TurnPolicy::default();
    let want_a = solo_a.push_track(7, &rows_a);
    assert_eq!(got_a, want_a);
    assert!(got_a.iter().all(|d| d.track_id == 7));
    assert!(got_b.is_empty(), "silence gives no decision");
    assert_eq!(
        want_a
            .iter()
            .map(|d| (d.step_idx, d.event))
            .collect::<Vec<_>>(),
        vec![(15, TurnEvent::Wait), (72, TurnEvent::BackchannelHold)]
    );
    // Track 0 via push() is just track_id 0.
    let mut zero = TurnPolicy::default();
    let d = zero.push(&rows_a);
    assert!(d.iter().all(|d| d.track_id == 0));
}

#[test]
fn model_is_shareable_across_media_threads() {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send>() {}
    send_sync::<TurnAdaptModel>();
    send::<TurnAdapt>();
}

#[test]
fn foreign_or_broken_files_are_rejected() {
    assert!(TurnAdaptModel::from_onnx_bytes(b"not an onnx model").is_err());
    // A valid ONNX protobuf that carries none of the graph's metadata is not the model.
    assert!(TurnAdaptModel::from_onnx_bytes(&[0x3a, 0x00]).is_err());
    let err = TurnAdaptModel::from_file("/nonexistent/turn-model.onnx").unwrap_err();
    assert!(format!("{err:#}").contains("turn-model.onnx"));
}
