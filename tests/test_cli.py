"""Tests for CLI arguments and pipeline execution."""

from pathlib import Path

from visionflow.cli import main


def test_cli_help(capsys) -> None:
    """Verify CLI prints help when --help is passed."""
    try:
        main(["--help"])
    except SystemExit as e:
        assert e.code == 0

    captured = capsys.readouterr()
    assert "VisionFlow: Real-time video analytics pipeline" in captured.out


def test_cli_run_on_synthetic_video(synthetic_video_path: Path, tmp_path: Path) -> None:
    """Verify running the CLI on synthetic video completes cleanly and saves output."""
    out_video = tmp_path / "cli_out.mp4"
    exit_code = main(
        [
            "run",
            "--source",
            str(synthetic_video_path),
            "--save",
            str(out_video),
            "--device",
            "cpu",
            "--conf",
            "0.2",
        ]
    )

    assert exit_code == 0
    assert out_video.is_file()
    assert out_video.stat().st_size > 0


def test_cli_run_with_no_trails(synthetic_video_path: Path, tmp_path: Path) -> None:
    """Verify running CLI with --no-trails flag."""
    out_video = tmp_path / "cli_no_trails.mp4"
    exit_code = main(
        [
            "run",
            "--source",
            str(synthetic_video_path),
            "--save",
            str(out_video),
            "--no-trails",
            "--device",
            "cpu",
        ]
    )
    assert exit_code == 0
    assert out_video.is_file()
