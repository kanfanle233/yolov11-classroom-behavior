# YOLOv11 Classroom Behavior Analysis · Script-Based Pipeline

Follow a classroom recording from pose detection to a timeline of candidate actions. The numbered Python scripts let you inspect each stage separately.

[Run script](scripts/09_run_pipeline.py) · [Visualization](web_viz) · [Multimodal edition with validation](https://github.com/kanfanle233/yolov11-classroom-pipeline)

## Getting started

Clone the project and inspect the available options.

```bash
git clone https://github.com/kanfanle233/yolov11-classroom-behavior.git
cd yolov11-classroom-behavior
python scripts/09_run_pipeline.py --help
```

This edition has no shared requirements file. Check the imports in the [scripts](scripts) you plan to run. The default models are `yolo11s-pose.pt` and `yolo11s.pt`. Supply local model paths with `--pose_model` and `--det_model` if needed.

## Analyze a recording

Place an authorized clip at `data/videos/demo1.mp4`. Keep student recordings, transcripts and identifying results private.

```bash
python scripts/09_run_pipeline.py --video data/videos/demo1.mp4
```

## Inspect the processing stages

| Stage | What to check |
| --- | --- |
| [Pose extraction](scripts/02_export_keypoints_jsonl.py) | Are body landmarks visible in the sampled frames? |
| [Tracking](scripts/03_track_and_smooth.py) | Does a track follow the same person across frames? |
| [Action rules](scripts/04_action_rules.py) | Which observations triggered an action label? |
| [Timeline](scripts/10_visualize_timeline.py) | Do event intervals match the original recording? |

Use `--from_step` to resume after an earlier stage has produced its files. Use `--skip_vis` to skip visualization. Review predicted actions against the recording before drawing conclusions.
