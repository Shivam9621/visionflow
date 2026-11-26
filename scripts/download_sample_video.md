# Sample Video Download Guide

To run local inference, tracking, and analytics benchmarks without committing large binary media files to Git, download a sample pedestrian or street traffic video.

## Recommended CC0 / Free Datasets & Videos

1. **Pexels Street / Pedestrian Videos:**
   - Search: "pedestrians walking city sidewalk" or "crosswalk traffic"
   - Example search URL: `https://www.pexels.com/search/videos/pedestrians%20walking/`
   - Download in **Full HD (1920x1080)** or **720p**.
   - Rename and place the downloaded video at:
     ```
     data/sample.mp4
     ```

2. **MOT17 / MOT20 Benchmark Clips (Optional for Tracking Evaluation):**
   - MOT17 pedestrian clips can be obtained from: `https://motchallenge.net/`

3. **Verifying Video Input:**
   Once saved to `data/sample.mp4`, verify the stream with:
   ```bash
   python -m visionflow.cli run --source data/sample.mp4 --show
   ```

*Note: The `data/` directory is excluded from version control in `.gitignore`.*
