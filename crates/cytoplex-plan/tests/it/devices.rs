//! Task 9.1 Done when: `explain()` names the device per node on a machine with and
//! without a GPU.
//!
//! The devices found are an argument of the physical plan (`PhysicalOptions::devices`),
//! so one test plans for every machine: no GPU, an Apple GPU (Metal), an NVIDIA GPU
//! (CUDA), and both kinds. Each optimized node's line names its device; host steps stay
//! on the CPU; `auto` puts the fused `normalize_total` + `log1p` pass on the GPU (its 9.2
//! kernels, noted as not bit-identical to the CPU) and falls back to the CPU out loud for
//! `scale` (no GPU kernel; `pca` has one since 9.8); an explicit GPU is refused before the run with
//! `CP-E504` (not found) or `CP-E501` (no kernel). The `on` step round-trips through the
//! plan JSON.
//!
//! Task 9.6 Done when: `device="cuda"` with a missing kernel raises `CP-E501`, and
//! `device="auto"` falls back to the CPU and says so in `explain()`, now that some steps
//! have kernels: a chain whose steps alternate between a GPU and the CPU (each step's
//! input computed on another device) shows the CPU steps' fallback notes and each GPU
//! step's block moves (`moves=cpu->metal->cpu`, rule 5: blocks live on the host between
//! steps), in text and JSON; `cuda` refuses the same chain with `CP-E501` naming the
//! first step without a kernel. The runs of such chains are in cytoplex-exec's
//! `pipeline.rs` (`a_chain_alternating_devices_...`) and `tests/test_devices.py`.
//!
//! Task 9.10: a `with_cells` or cell filter is placed whole by its leaves (rule 6): one
//! reading only QC metrics and table columns runs on a GPU, one that also reads a feature's
//! values falls back to the CPU under `auto` and is refused (`CP-E501`) by a named GPU.
#![allow(clippy::unwrap_used)]

use crate::support;

use std::sync::Arc;

use cytoplex_core::{BinaryOp, CellExpr, Expr, FeatureExpr, Literal, QcMetric, StrFunction};
use cytoplex_plan::{
    Device, DeviceRequest, Devices, Explain, PhysicalOptions, PhysicalPlan, Plan, WgpuBackend,
};

use support::scan;

const NO_GPU: Devices = Devices::CPU_ONLY;
const MAC: Devices = Devices::new(false, Some(WgpuBackend::Metal));
const CUDA: Devices = Devices::new(true, None);
const BOTH: Devices = Devices::new(true, Some(WgpuBackend::Vulkan));
const VULKAN: Devices = Devices::new(false, Some(WgpuBackend::Vulkan));

/// What `auto` shows for a step with a Metal kernel: task 12.7 measured every Metal
/// kernel slower than the CPU, so `auto` keeps them on the CPU (`Device::auto_picks`).
const METAL_SLOWER: &str = "cpu (auto: cpu faster than metal)";

/// A metadata filter (a host step), a fused `normalize_total` + `log1p` pass and `scale`
/// (compute steps), then `on(device=request)`.
fn pipeline(request: DeviceRequest) -> Arc<Plan> {
    let score = Expr::binary(
        CellExpr::column("score"),
        BinaryOp::Gt,
        Literal::Float(-2.0),
    );
    scan()
        .filter_cells(&score.unwrap())
        .unwrap()
        .normalize_total(Some(1e4), Some("counts"), "norm")
        .unwrap()
        .log1p(Some("norm"), "logn")
        .unwrap()
        .scale(Some("logn"), "scaled", true, Some(10.0))
        .unwrap()
        .on_device(request)
        .unwrap()
}

fn physical(plan: &Arc<Plan>, devices: Devices) -> PhysicalPlan {
    plan.physical(PhysicalOptions {
        devices,
        ..PhysicalOptions::default()
    })
}

/// The `[device=...` part of each optimized node line, by node name (top down).
fn devices_per_node(plan: &Arc<Plan>, devices: Devices) -> Vec<(String, String)> {
    let text = Explain::new(plan, &physical(plan, devices)).to_string();
    let optimized = text.split("optimized plan").nth(1).unwrap();
    optimized
        .lines()
        .filter(|line| line.trim_start().starts_with('#'))
        .map(|line| {
            let name = line.split_whitespace().nth(1).unwrap().to_owned();
            let device = line.split("[device=").nth(1).unwrap();
            let device = device.split(" passes=").next().unwrap().to_owned();
            (name, device)
        })
        .collect()
}

fn device_of<'a>(nodes: &'a [(String, String)], name: &str) -> &'a str {
    &nodes
        .iter()
        .find(|(node, _)| node == name)
        .unwrap_or_else(|| panic!("no {name} in {nodes:?}"))
        .1
}

#[test]
fn every_node_names_its_device_with_and_without_a_gpu() {
    for (devices, maps, auto) in [
        (
            NO_GPU,
            "cpu (auto: no gpu found)",
            "cpu (auto: no gpu found)",
        ),
        (MAC, METAL_SLOWER, "cpu (auto: no gpu kernel)"),
        (
            VULKAN,
            "vulkan (within 1e-6 of cpu) moves=cpu->vulkan->cpu",
            "cpu (auto: no gpu kernel)",
        ),
        (
            CUDA,
            "cuda (within 1e-6 of cpu) moves=cpu->cuda->cpu",
            "cpu (auto: no gpu kernel)",
        ),
        (
            BOTH,
            "cuda (within 1e-6 of cpu) moves=cpu->cuda->cpu",
            "cpu (auto: no gpu kernel)",
        ),
    ] {
        let nodes = devices_per_node(&pipeline(DeviceRequest::Auto), devices);
        assert_eq!(nodes.len(), 4, "{nodes:?}");
        // Host steps run on the CPU, without a note.
        for host in ["FILTER_CELLS", "SCAN"] {
            assert_eq!(device_of(&nodes, host), "cpu", "{devices}: {host}");
        }
        // Compute steps: the maps on the first GPU (CUDA first), scale on the CPU out loud.
        assert_eq!(device_of(&nodes, "FUSED_ELEMENTWISE"), maps, "{devices}");
        assert_eq!(device_of(&nodes, "SCALE"), auto, "{devices}");
        // The header names the request and the devices found.
        let text = Explain::new(
            &pipeline(DeviceRequest::Auto),
            &physical(&pipeline(DeviceRequest::Auto), devices),
        )
        .to_string();
        assert!(
            text.contains(&format!("\n  device auto (found: {devices})\n")),
            "{text}"
        );
    }
}

#[test]
fn explicit_gpus_are_marked_and_refused_before_the_run() {
    let cases = [
        (
            DeviceRequest::Metal,
            MAC,
            "metal (no kernel: CP-E501 when run)",
            "CP-E501",
        ),
        (
            DeviceRequest::Wgpu,
            MAC,
            "metal (no kernel: CP-E501 when run)",
            "CP-E501",
        ),
        (
            DeviceRequest::Cuda,
            CUDA,
            "cuda (no kernel: CP-E501 when run)",
            "CP-E501",
        ),
        (
            DeviceRequest::Wgpu,
            BOTH,
            "vulkan (no kernel: CP-E501 when run)",
            "CP-E501",
        ),
        (
            DeviceRequest::Cuda,
            MAC,
            "cuda (not found: CP-E504 when run)",
            "CP-E504",
        ),
        (
            DeviceRequest::Metal,
            BOTH,
            "metal (not found: CP-E504 when run)",
            "CP-E504",
        ),
        (
            DeviceRequest::Wgpu,
            NO_GPU,
            "wgpu (not found: CP-E504 when run)",
            "CP-E504",
        ),
    ];
    for (request, devices, shown, code) in cases {
        let plan = pipeline(request);
        let nodes = devices_per_node(&plan, devices);
        assert_eq!(device_of(&nodes, "SCALE"), shown, "{request} on {devices}");
        if code == "CP-E501" {
            // The maps have their 9.2 kernels: on the GPU asked for.
            let gpu = shown.split(' ').next().unwrap();
            let maps = format!("{gpu} (within 1e-6 of cpu) moves=cpu->{gpu}->cpu");
            assert_eq!(device_of(&nodes, "FUSED_ELEMENTWISE"), maps);
        } else {
            assert_eq!(device_of(&nodes, "FUSED_ELEMENTWISE"), shown);
        }
        assert_eq!(device_of(&nodes, "SCAN"), "cpu");
        let error = physical(&plan, devices).device_error().unwrap();
        assert_eq!(error.code(), code, "{request} on {devices}");
        let message = error.to_string();
        if code == "CP-E501" {
            // The first step (from the scan up) without a kernel: scale.
            assert!(message.contains("'scale'"), "{message}");
        } else {
            assert!(
                message.contains(&format!("(found: {devices})")),
                "{message}"
            );
            assert!(
                message.contains(&format!("device '{request}'")),
                "{message}"
            );
        }
    }
}

#[test]
fn cpu_plans_run_and_print_as_before() {
    for devices in [NO_GPU, MAC, BOTH] {
        for plan in [
            pipeline(DeviceRequest::Cpu),
            pipeline(DeviceRequest::Cpu).input().cloned().unwrap(),
        ] {
            let physical = physical(&plan, devices);
            assert!(physical.device_error().is_none());
            assert!(
                physical
                    .executions()
                    .iter()
                    .all(|execution| execution.device() == Some(Device::Cpu))
            );
            let text = Explain::new(&plan, &physical).to_string();
            // No device line for a CPU plan, and no notes.
            assert!(!text.contains("\n  device "), "{text}");
            assert!(!text.contains("(auto"), "{text}");
        }
        // auto falls back but still runs: no error.
        assert!(
            physical(&pipeline(DeviceRequest::Auto), devices)
                .device_error()
                .is_none()
        );
    }
    assert_eq!(scan().device_request(), DeviceRequest::Cpu);
}

#[test]
fn the_last_on_decides_for_the_whole_plan() {
    let plan = scan()
        .on_device(DeviceRequest::Cuda)
        .unwrap()
        .log1p(Some("counts"), "logn")
        .unwrap()
        .on_device(DeviceRequest::Auto)
        .unwrap();
    assert_eq!(plan.device_request(), DeviceRequest::Auto);
    // A step added after `on` keeps the plan's request.
    let later = plan.log1p(Some("logn"), "again").unwrap();
    assert_eq!(later.device_request(), DeviceRequest::Auto);
    let physical = physical(&later, MAC);
    assert_eq!(physical.device_request(), DeviceRequest::Auto);
    assert!(physical.device_error().is_none());
    assert_eq!(physical.estimate().device(), DeviceRequest::Auto);
    // `on` after a sink is refused like any step.
    let sunk = scan().sink(cytoplex_plan::Sink::Zarr {
        path: "out.cpx".to_owned(),
    });
    let refused = sunk.unwrap().on_device(DeviceRequest::Auto).err().unwrap();
    assert_eq!(refused.code(), "CP-E216");
}

#[test]
fn the_on_step_round_trips_through_the_plan_json() {
    for request in [
        DeviceRequest::Cpu,
        DeviceRequest::Auto,
        DeviceRequest::Cuda,
        DeviceRequest::Wgpu,
        DeviceRequest::Metal,
    ] {
        let plan = pipeline(request);
        let json = plan.to_json();
        assert!(
            json.contains(r#""method": "on""#) || json.contains(r#""method":"on""#),
            "{json}"
        );
        let read = Plan::from_json(&json).unwrap();
        assert_eq!(read.to_json(), json);
        assert_eq!(read.device_request(), request);
        assert!(cytoplex_plan::validate_plan_json(&json).is_empty());
    }
    let json = pipeline(DeviceRequest::Auto)
        .to_json()
        .replace(r#""device": "auto""#, r#""device": "gpu""#)
        .replace(r#""device":"auto""#, r#""device":"gpu""#);
    let error = Plan::from_json(&json).err().unwrap();
    assert_eq!(error.code(), "CP-E215");
    assert!(error.to_string().contains("'gpu'"), "{error}");
}

#[test]
fn an_on_between_maps_does_not_stop_their_fusion() {
    let fused = |plan: Arc<Plan>| {
        let physical = physical(&plan, MAC);
        let names: Vec<&str> = physical
            .optimized()
            .nodes()
            .iter()
            .map(|node| node.name())
            .collect();
        (names, physical.estimate().passes())
    };
    let middle = scan()
        .normalize_total(Some(1e4), Some("counts"), "norm")
        .unwrap()
        .on_device(DeviceRequest::Auto)
        .unwrap()
        .log1p(Some("norm"), "logn")
        .unwrap();
    let end = scan()
        .normalize_total(Some(1e4), Some("counts"), "norm")
        .unwrap()
        .log1p(Some("norm"), "logn")
        .unwrap()
        .on_device(DeviceRequest::Auto)
        .unwrap();
    assert_eq!(fused(middle.clone()), fused(end));
    assert_eq!(fused(middle).0, ["SCAN", "FUSED_ELEMENTWISE"]);
}

/// A chain alternating devices under `auto` on a GPU: the fused `normalize_total` +
/// `log1p` pass (GPU kernels), a cell filter on a feature's values (no GPU kernel: the
/// CPU; a filter on QC metrics alone has one since 9.10), a
/// second `normalize_total` (GPU) reading the filter's output, then `scale` (CPU).
fn alternating(request: DeviceRequest) -> Arc<Plan> {
    let value = CellExpr::feature_values(Some("logn".to_owned()), "G0");
    let expressed = Expr::binary(value, BinaryOp::GtEq, Literal::Float(0.0)).unwrap();
    scan()
        .normalize_total(Some(1e4), Some("counts"), "norm")
        .unwrap()
        .log1p(Some("norm"), "logn")
        .unwrap()
        .filter_cells(&expressed)
        .unwrap()
        .normalize_total(Some(1e4), Some("logn"), "renorm")
        .unwrap()
        .scale(Some("renorm"), "scaled", true, Some(10.0))
        .unwrap()
        .on_device(request)
        .unwrap()
}

#[test]
fn auto_moves_blocks_between_devices_and_says_so_at_each_step() {
    let gpu = |name: &str| format!("{name} (within 1e-6 of cpu) moves=cpu->{name}->cpu");
    for (devices, on_gpu, on_cpu) in [
        (VULKAN, gpu("vulkan"), "cpu (auto: no gpu kernel)"),
        (CUDA, gpu("cuda"), "cpu (auto: no gpu kernel)"),
        (BOTH, gpu("cuda"), "cpu (auto: no gpu kernel)"),
    ] {
        let plan = alternating(DeviceRequest::Auto);
        let nodes = devices_per_node(&plan, devices);
        let expected = [
            ("SCALE", on_cpu),
            ("NORMALIZE_TOTAL", on_gpu.as_str()),
            ("FILTER_CELLS", on_cpu),
            ("FUSED_ELEMENTWISE", on_gpu.as_str()),
            ("SCAN", "cpu"),
        ];
        let shown: Vec<(&str, &str)> = nodes
            .iter()
            .map(|(name, device)| (name.as_str(), device.as_str()))
            .collect();
        assert_eq!(shown, expected, "{devices}");
        // Each compute step's input was computed on another device, and it runs.
        let physical = physical(&plan, devices);
        assert!(physical.device_error().is_none(), "{devices}");
        let optimized = physical.optimized().nodes();
        let device_of_node = |index: usize| physical.executions()[index].device().unwrap();
        let mut crossings = 0;
        for (index, node) in optimized.iter().enumerate() {
            let Some(input) = node.input() else { continue };
            if node.name() != "SCAN" && device_of_node(index) != device_of_node(input) {
                crossings += 1;
            }
        }
        // scan -> gpu maps -> cpu filter -> gpu normalize -> cpu scale.
        assert_eq!(crossings, 4, "{devices}");
        // The JSON says the same: moves on the GPU steps, `null` on the CPU ones.
        let json: serde_json::Value =
            serde_json::from_str(&Explain::new(&plan, &physical).to_json()).unwrap();
        let moves: Vec<(&str, Option<&str>)> = json["optimized"]["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|node| (node["name"].as_str().unwrap(), node["moves"].as_str()))
            .collect();
        let gpu_name = on_gpu.split(' ').next().unwrap();
        let moved = format!("cpu->{gpu_name}->cpu");
        assert_eq!(
            moves,
            [
                ("SCALE", None),
                ("NORMALIZE_TOTAL", Some(moved.as_str())),
                ("FILTER_CELLS", None),
                ("FUSED_ELEMENTWISE", Some(moved.as_str())),
                ("SCAN", None),
            ],
            "{devices}"
        );
    }
    // Metal (task 12.7): every compute step on the CPU, each saying why, nothing moves.
    let nodes = devices_per_node(&alternating(DeviceRequest::Auto), MAC);
    let shown: Vec<(&str, &str)> = nodes
        .iter()
        .map(|(name, device)| (name.as_str(), device.as_str()))
        .collect();
    assert_eq!(
        shown,
        [
            ("SCALE", "cpu (auto: no gpu kernel)"),
            ("NORMALIZE_TOTAL", METAL_SLOWER),
            ("FILTER_CELLS", "cpu (auto: no gpu kernel)"),
            ("FUSED_ELEMENTWISE", METAL_SLOWER),
            ("SCAN", "cpu"),
        ]
    );
    let physical_mac = physical(&alternating(DeviceRequest::Auto), MAC);
    assert!(
        physical_mac
            .executions()
            .iter()
            .all(|execution| execution.device() == Some(Device::Cpu))
    );
    // No GPU: every compute step on the CPU, said so, and nothing moves.
    let nodes = devices_per_node(&alternating(DeviceRequest::Auto), NO_GPU);
    for (name, device) in &nodes {
        let expected = if name == "SCAN" {
            "cpu"
        } else {
            "cpu (auto: no gpu found)"
        };
        assert_eq!(device, expected, "{name}");
    }
}

#[test]
fn a_named_gpu_refuses_a_chain_with_a_step_it_has_no_kernel_for() {
    for (request, devices, gpu) in [
        (DeviceRequest::Cuda, CUDA, "cuda"),
        (DeviceRequest::Cuda, BOTH, "cuda"),
        (DeviceRequest::Metal, MAC, "metal"),
        (DeviceRequest::Wgpu, BOTH, "vulkan"),
    ] {
        let plan = alternating(request);
        let nodes = devices_per_node(&plan, devices);
        let refused = format!("{gpu} (no kernel: CP-E501 when run)");
        let runs = format!("{gpu} (within 1e-6 of cpu) moves=cpu->{gpu}->cpu");
        assert_eq!(device_of(&nodes, "FILTER_CELLS"), refused);
        assert_eq!(device_of(&nodes, "SCALE"), refused);
        assert_eq!(device_of(&nodes, "FUSED_ELEMENTWISE"), runs);
        assert_eq!(device_of(&nodes, "NORMALIZE_TOTAL"), runs);
        // Never a silent fall back to the CPU: the whole run is refused, naming the
        // first step (from the scan up) the GPU has no kernel for.
        let error = physical(&plan, devices).device_error().unwrap();
        assert_eq!(error.code(), "CP-E501", "{request} on {devices}");
        let message = error.to_string();
        assert!(message.contains("'filter_cells'"), "{message}");
        assert!(message.contains(gpu), "{message}");
        assert!(!message.contains("'scale'"), "{message}");
    }
}

/// QC columns (each metric), a filter on a QC metric and a column, then a column mixing
/// a QC metric with a feature's values, then `on(device=request)`.
fn qc_steps(request: DeviceRequest) -> Arc<Plan> {
    let qc = |metric| CellExpr::qc(Some("counts".to_owned()), metric).unwrap();
    let in_set = || FeatureExpr::column("symbol").str(StrFunction::StartsWith("S1".to_owned()));
    let kept = Expr::binary(
        Expr::binary(
            qc(QcMetric::FeaturesDetected),
            BinaryOp::Gt,
            Literal::Int(0),
        )
        .unwrap(),
        BinaryOp::And,
        Expr::binary(
            CellExpr::column("score"),
            BinaryOp::Gt,
            Literal::Float(-2.0),
        )
        .unwrap(),
    )
    .unwrap();
    let mixed = Expr::binary(
        qc(QcMetric::TotalCounts),
        BinaryOp::Add,
        CellExpr::feature_values(Some("counts".to_owned()), "G0"),
    )
    .unwrap();
    scan()
        .with_cells([
            ("total".to_owned(), qc(QcMetric::TotalCounts)),
            ("detected".to_owned(), qc(QcMetric::FeaturesDetected)),
            (
                "in_set".to_owned(),
                qc(QcMetric::TotalCountsIn {
                    features: in_set().unwrap(),
                }),
            ),
            (
                "percent".to_owned(),
                qc(QcMetric::PercentCountsIn {
                    features: in_set().unwrap(),
                }),
            ),
        ])
        .unwrap()
        .filter_cells(&kept)
        .unwrap()
        .with_cells([("mixed".to_owned(), mixed)])
        .unwrap()
        .on_device(request)
        .unwrap()
}

#[test]
fn qc_steps_are_placed_by_their_leaves() {
    let gpu = |name: &str| format!("{name} (within 1e-6 of cpu) moves=cpu->{name}->cpu");
    for (devices, on_gpu) in [
        (MAC, METAL_SLOWER.to_owned()),
        (VULKAN, gpu("vulkan")),
        (CUDA, gpu("cuda")),
        (BOTH, gpu("cuda")),
    ] {
        let nodes = devices_per_node(&qc_steps(DeviceRequest::Auto), devices);
        let shown: Vec<(&str, &str)> = nodes
            .iter()
            .map(|(name, device)| (name.as_str(), device.as_str()))
            .collect();
        assert_eq!(
            shown,
            [
                ("WITH_CELLS", "cpu (auto: no gpu kernel)"),
                // Predicate pushdown runs the filter first.
                ("WITH_CELLS", on_gpu.as_str()),
                ("FILTER_CELLS", on_gpu.as_str()),
                ("SCAN", "cpu"),
            ],
            "{devices}"
        );
    }
    // A named GPU refuses the mixed column, naming its step.
    for (request, devices, gpu) in [
        (DeviceRequest::Metal, MAC, "metal"),
        (DeviceRequest::Cuda, CUDA, "cuda"),
    ] {
        let plan = qc_steps(request);
        let nodes = devices_per_node(&plan, devices);
        assert_eq!(nodes[0].1, format!("{gpu} (no kernel: CP-E501 when run)"));
        let error = physical(&plan, devices).device_error().unwrap();
        assert_eq!(error.code(), "CP-E501");
        assert!(error.to_string().contains("'with_cells'"), "{error}");
    }
    // The CPU and no GPU: as before 9.10.
    for (name, device) in devices_per_node(&qc_steps(DeviceRequest::Auto), NO_GPU) {
        let expected = if name == "SCAN" {
            "cpu"
        } else {
            "cpu (auto: no gpu found)"
        };
        assert_eq!(device, expected, "{name}");
    }
}
