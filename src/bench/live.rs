//! Opt-in image replay for real OpenAI-compatible vision servers.
//! Only grounding rows are meaningful here. Native capture has its own CLI benchmark.
use std::{env, fs, path::PathBuf};

use deskdive::{
    bench::{self, BenchOptions, GroundingCase},
    desktop::{FakeDesktop, MonitorInfo, NormPoint, Rect},
    models::routing::{ProfileConfig, RoutingConfig, build_models},
};
use serde_json::{Value, json};

// The editor rectangles exclude the dropdown arrows. All four controls are 34 px high.
// Score the inscribed circle, independent of any model's coordinate convention.
fn targets() -> Vec<GroundingCase> {
    [
        ("Close button in the Replace dialog", 466., 610.5),
        ("Search for: input box", 679., 313.5),
        ("Replace with: input box", 679., 359.5),
        ("Replace All button", 585., 610.5),
    ]
    .into_iter()
    .map(|(query, x, y)| GroundingCase {
        query: query.into(),
        expected: NormPoint {
            x: x / 1279.,
            y: y / 799.,
        },
        tolerance_px: 16.,
    })
    .collect()
}

#[tokio::test]
#[ignore = "requires DESKDIVE_GROUNDER_MODEL and a running vision server"]
async fn grounder_ui_round_trip() {
    let model = env::var("DESKDIVE_GROUNDER_MODEL").expect("set DESKDIVE_GROUNDER_MODEL");
    let endpoint =
        env::var("DESKDIVE_GROUNDER_URL").unwrap_or_else(|_| "http://127.0.0.1:8001/v1".into());
    let temp = tempfile::tempdir().unwrap();
    let root =
        env::var_os("DESKDIVE_GROUNDER_OUT").map_or_else(|| temp.path().to_owned(), PathBuf::from);
    let mut config = RoutingConfig::default();
    config.routing.motor = "vision".into();
    config.profiles.insert(
        "vision".into(),
        ProfileConfig {
            adapter: "openai-grounding".into(),
            model: Some(model.clone()),
            endpoint: Some(endpoint),
            api_key_env: None,
            thinking: None,
            reasoning_effort: None,
            voice: None,
        },
    );
    let models = build_models(&config).unwrap();
    let frame = image::open("engine/vlx/tests/fixtures/replace-open.png")
        .unwrap()
        .into_rgba8();
    assert_eq!(frame.dimensions(), (1280, 800));
    let desktop = FakeDesktop::with_monitors(vec![MonitorInfo {
        id: "fixture".into(),
        primary: true,
        scale_factor: 1.,
        bounds: Rect {
            x: 0,
            y: 0,
            width: 1280,
            height: 800,
        },
    }])
    .unwrap();
    desktop.set_frame(frame).unwrap();

    let ui = targets();
    for (suite, cases, count) in [("calibration", &[][..], 3), ("ui", &ui[..], 4)] {
        let output = root.join(suite);
        bench::run_benchmarks_with(
            &output,
            &desktop,
            &models,
            None,
            BenchOptions {
                grounders: &[],
                targets: cases,
            },
        )
        .await
        .unwrap();
        let lines = fs::read_to_string(output.join("samples.jsonl")).unwrap();
        let mut rows: Vec<Value> = lines
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .filter(|s: &Value| s["metric"] == "grounding")
            .collect();
        assert_eq!(rows.len(), count);
        for (index, row) in rows.iter_mut().enumerate() {
            if let Some(case) = cases.get(index) {
                row["target"] = json!(case.query);
                row["expected"] = json!(case.expected);
                row["tolerance_px"] = json!(case.tolerance_px);
            }
        }
        let summaries: Vec<Value> =
            serde_json::from_slice(&fs::read(output.join("summary.json")).unwrap()).unwrap();
        let summary = summaries
            .iter()
            .find(|s| s["metric"] == "grounding")
            .unwrap();
        // Count malformed answers as unsuccessful attempts for model selection.
        let hits = rows.iter().filter(|r| r["status"] == "passed").count();
        let report = json!({"suite":suite, "model":model, "hits":hits, "attempts":count,
            "accuracy":hits as f64 / count as f64, "p50_ms":summary["p50_ms"],
            "p95_ms":summary["p95_ms"], "cases":rows});
        println!("{report}");
        fs::write(
            output.join("grounding.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
}
