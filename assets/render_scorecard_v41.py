#!/usr/bin/env python3
"""Render publication-grade 2400x1350 Aoi-64 vs Mars v4 Pulsar Dark Edition PNG scorecard."""

import os
import shutil
import struct
import subprocess
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
HTML_PATH = OUT_DIR / "aoi64_v45_scorecard.html"
PNG_V45 = OUT_DIR / "aoi64_v45_scorecard_pulsar.png"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Aoi-64 vs Mars v4 Scorecard — Pulsar Dark Edition</title>
<style>
  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  html, body {
    width: 2400px;
    height: 1350px;
    overflow: hidden;
    background: #0a0314;
    background-image:
      radial-gradient(ellipse 68% 54% at 82% 8%, rgba(50, 152, 250, 0.085) 0%, rgba(184, 42, 255, 0.04) 38%, rgba(10, 3, 20, 0) 72%),
      radial-gradient(ellipse 60% 50% at 14% 92%, rgba(184, 42, 255, 0.06) 0%, rgba(10, 3, 20, 0) 70%),
      linear-gradient(180deg, #10051f 0%, #0a0314 48%, #08020f 100%);
    color: #eef1ff;
    font-family: "Adwaita Sans", "Noto Sans", "Liberation Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }

  .canvas {
    width: 2400px;
    height: 1350px;
    padding: 66px 88px 54px 88px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }

  /* ── HEADER ───────────────────────────────────────────── */
  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 44px;
  }

  .header-left {
    flex: 1 1 auto;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .eyebrow {
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", "Liberation Mono", monospace;
    font-size: 21px;
    font-weight: 500;
    letter-spacing: 0.065em;
    color: #aa5abc;
    text-transform: uppercase;
    white-space: nowrap;
  }

  .headline {
    font-family: "Adwaita Sans", "Noto Sans", sans-serif;
    font-size: 47px;
    font-weight: 900;
    letter-spacing: -0.028em;
    line-height: 1.08;
    color: #ffffff;
    white-space: nowrap;
  }

  .subtitle {
    font-family: "Adwaita Sans", "Noto Sans", sans-serif;
    font-size: 25.5px;
    font-weight: 400;
    letter-spacing: -0.005em;
    color: #9ca2bd;
    white-space: nowrap;
  }

  .pill {
    flex: 0 0 568px;
    background: linear-gradient(155deg, rgba(50, 152, 250, 0.14) 0%, rgba(61, 242, 242, 0.06) 100%), #11142c;
    border: 2.5px solid #3df2f2;
    border-radius: 22px;
    box-shadow:
      0 0 32px rgba(61, 242, 242, 0.14),
      inset 0 1px 0 rgba(89, 255, 255, 0.18);
    padding: 24px 26px 22px 26px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 5px;
  }

  .pill-score {
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", monospace;
    font-size: 82px;
    font-weight: 800;
    line-height: 1.0;
    letter-spacing: -0.03em;
    color: #3df2f2;
    text-shadow: 0 0 24px rgba(61, 242, 242, 0.25);
  }

  .pill-opp {
    font-family: "Adwaita Sans", "Noto Sans", sans-serif;
    font-size: 24.5px;
    font-weight: 700;
    color: #eef1ff;
    margin-top: 6px;
    white-space: nowrap;
  }

  .pill-wdl {
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", monospace;
    font-size: 19.5px;
    font-weight: 500;
    color: #9ca2bd;
    margin-top: 3px;
    white-space: nowrap;
  }

  .header-rule {
    width: 100%;
    height: 2.5px;
    background: linear-gradient(90deg, #3298fa 0%, #b82aff 52%, #3df2f2 100%);
    margin-top: 34px;
    margin-bottom: 42px;
    border-radius: 2px;
    box-shadow: 0 0 14px rgba(184, 42, 255, 0.28);
  }

  /* ── CARDS GRID (SYMMETRIC 2-BAR LEFT / 2-BAR RIGHT) ──── */
  .cards {
    flex: 1 1 auto;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 44px;
    min-height: 0;
  }

  .card {
    background: #130822;
    border: 1.5px solid #2d1847;
    border-radius: 24px;
    box-shadow:
      0 14px 38px rgba(4, 1, 10, 0.58),
      inset 0 1px 0 rgba(224, 230, 255, 0.05);
    padding: 46px 48px 38px 48px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }

  .card-top {
    display: flex;
    flex-direction: column;
  }

  .card-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 44px;
  }

  .card-title {
    font-family: "Adwaita Sans", "Noto Sans", sans-serif;
    font-size: 31px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
    white-space: nowrap;
  }

  .card-meta {
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", monospace;
    font-size: 21px;
    font-weight: 500;
    color: #aa5abc;
    white-space: nowrap;
  }

  /* ── IDENTICAL 2-ROW RHYTHM ON BOTH CARDS ─────────────── */
  .bar-rows {
    display: flex;
    flex-direction: column;
    gap: 54px;
  }

  .metric-row {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .metric-row-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
  }

  .metric-label {
    font-family: "Adwaita Sans", "Noto Sans", sans-serif;
    font-size: 27px;
    font-weight: 700;
    letter-spacing: -0.012em;
    color: #eef1ff;
    white-space: nowrap;
  }

  .metric-val {
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", monospace;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #e0e6ff;
    white-space: nowrap;
  }

  .metric-val.cyan {
    color: #3df2f2;
  }

  .metric-val.cyan .pct {
    color: #59ffff;
  }

  .metric-val.magenta {
    color: #d25dff;
  }

  .bar-track {
    position: relative;
    width: 100%;
    height: 70px;
    background: #1e0f33;
    border: 1px solid rgba(170, 90, 188, 0.14);
    border-radius: 15px;
    overflow: hidden;
    display: flex;
    align-items: center;
  }

  .bar-fill {
    height: 100%;
    border-radius: 14px 8px 8px 14px;
    position: relative;
  }

  .bar-fill.fullish {
    border-radius: 14px 12px 12px 14px;
  }

  .bar-fill.slate {
    background: linear-gradient(90deg, #4b3f69 0%, #5c4e7d 100%);
  }

  .bar-fill.cyan-grad {
    background: linear-gradient(90deg, #3298fa 0%, #3df2f2 100%);
  }

  .bar-fill.magenta-grad {
    background: linear-gradient(90deg, #7e34d4 0%, #b82aff 100%);
  }

  .metric-sub {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 14px;
    font-family: "Adwaita Sans", "Noto Sans", sans-serif;
    font-size: 19.5px;
    font-weight: 400;
    color: #9ca2bd;
    white-space: nowrap;
  }

  /* Parity dashed tick at exact 50% */
  .tick-parity {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 0;
    border-left: 3.5px dashed rgba(238, 241, 255, 0.88);
    filter: drop-shadow(0 0 2px rgba(8, 2, 15, 0.92));
    transform: translateX(-1.75px);
    z-index: 4;
    pointer-events: none;
  }

  /* Pulsar Orange comparison tick (Mars v4 53.12%) */
  .tick-orange {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 4.5px;
    background: #ff7a4d;
    border-radius: 2px;
    box-shadow: 0 0 0 2px rgba(10, 3, 20, 0.88);
    transform: translateX(-2.25px);
    z-index: 5;
    pointer-events: none;
  }

  /* ── RIGHT CARD HIGHLIGHT ROW (ABOVE AXIS DIVIDER) ────── */
  .right-legend {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    margin-bottom: 20px;
    font-size: 19.5px;
    color: #9ca2bd;
    white-space: nowrap;
  }

  .right-legend .hl-cyan {
    color: #3df2f2;
    font-weight: 800;
  }

  .legend-right {
    display: inline-flex;
    align-items: center;
    gap: 10px;
  }

  .orange-swatch {
    display: inline-block;
    width: 5px;
    height: 18px;
    border-radius: 2px;
    background: #ff7a4d;
  }

  /* ── CARD FOOTERS (ALIGNED HORIZONTALLY!) ─────────────── */
  .card-divider {
    width: 100%;
    height: 1.5px;
    background: #281542;
    margin-bottom: 22px;
  }

  .left-footer {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    font-size: 21.5px;
    color: #9ca2bd;
    white-space: nowrap;
    height: 28px;
    line-height: 28px;
  }

  .left-footer strong {
    font-weight: 700;
    color: #eef1ff;
  }

  .left-footer-right {
    font-family: "Adwaita Sans", "Noto Sans", sans-serif;
    font-size: 21.5px;
    font-weight: 700;
    color: #3df2f2;
    white-space: nowrap;
  }

  .axis {
    position: relative;
    width: 100%;
    height: 28px;
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", monospace;
    font-size: 21px;
    font-weight: 500;
    color: #9ca2bd;
  }

  .axis span {
    position: absolute;
    top: 0;
    line-height: 28px;
  }

  .axis .t0   { left: 0%;   transform: translateX(0%); }
  .axis .t25  { left: 25%;  transform: translateX(-50%); }
  .axis .t50  { left: 50%;  transform: translateX(-50%); font-weight: 800; color: #ffffff; }
  .axis .t75  { left: 75%;  transform: translateX(-50%); }
  .axis .t100 { left: 100%; transform: translateX(-100%); }

  /* ── BOTTOM GLOBAL FOOTER ─────────────────────────────── */
  .footer-wrap {
    margin-top: 38px;
  }

  .footer-rule {
    width: 100%;
    height: 1.5px;
    background: #261340;
    margin-bottom: 22px;
  }

  .footer {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 32px;
  }

  .footer-left {
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", monospace;
    font-size: 20.5px;
    font-weight: 400;
    color: #9ca2bd;
    white-space: nowrap;
  }

  .footer-right {
    font-family: "JetBrainsMono Nerd Font", "Adwaita Mono", monospace;
    font-size: 25px;
    font-weight: 800;
    color: #3df2f2;
    white-space: nowrap;
  }
</style>
</head>
<body>
  <div class="canvas">
    <div>
      <!-- HEADER -->
      <div class="header">
        <div class="header-left">
          <div class="eyebrow">EQUAL-CLOCK OTHELLO &middot; 256-GAME OFFICIAL MATCH &middot; NO BOOK &middot; RX 9070 XT VS PUBLISHED RTX 4090</div>
          <div class="headline">63.58 KiB Aoi-64 Tops Mars v4 Over 256 Games vs Egaroucid 7.8.2</div>
          <div class="subtitle">65,104 B Q1.15 CU-LDS &middot; 1.8&times; faster live MCTS &middot; 0 spills &middot; 0 leaks &middot; 95% CI [50.52%, 62.57%]</div>
        </div>
        <div class="pill">
          <div class="pill-score">56.64%</div>
          <div class="pill-opp">vs 16T Egaroucid 7.8.2 L20 (256g)</div>
          <div class="pill-wdl">Mars v4: 53.12% &middot; +3.52% (+24.7 Elo)</div>
        </div>
      </div>

      <div class="header-rule"></div>
    </div>

    <!-- TWO-CARD BODY (SYMMETRIC 2-BAR LEFT / 2-BAR RIGHT) -->
    <div class="cards">
      <!-- LEFT CARD -->
      <div class="card">
        <div class="card-top">
          <div class="card-header">
            <div class="card-title">Throughput &amp; Footprint</div>
            <div class="card-meta">0 to 1.8M sims/s scale</div>
          </div>

          <div class="bar-rows">
            <!-- Bar 1: Mars v4 -->
            <div class="metric-row">
              <div class="metric-row-top">
                <div class="metric-label">Mars v4 (RTX 4090, published)</div>
                <div class="metric-val">918K sims/s</div>
              </div>
              <div class="bar-track">
                <div class="bar-fill slate" style="width: 51.00%;"></div>
              </div>
              <div class="metric-sub">
                <span>63.80 KiB Q1.15 (31.90 KiB INT8)</span>
                <span>948K bd/s raw GPU</span>
              </div>
            </div>

            <!-- Bar 2: Aoi-64 OX25n_soup -->
            <div class="metric-row">
              <div class="metric-row-top">
                <div class="metric-label">Aoi-64 OX25n_soup (RX 9070 XT)</div>
                <div class="metric-val cyan">1.67M sims/s <span class="pct">(1.82&times;)</span></div>
              </div>
              <div class="bar-track">
                <div class="bar-fill cyan-grad fullish" style="width: 92.78%;"></div>
              </div>
              <div class="metric-sub">
                <span>63.58 KiB Q1.15 &middot; 100% CU-LDS</span>
                <span>2.49&ndash;3.10M evals/s raw</span>
              </div>
            </div>
          </div>
        </div>

        <div>
          <div class="card-divider"></div>
          <div class="left-footer">
            <span>vs Egaroucid 7.8.2 (36.47 MiB): <strong>588&times; smaller</strong></span>
            <span class="left-footer-right">0 overruns &middot; 0 illegal</span>
          </div>
        </div>
      </div>

      <!-- RIGHT CARD -->
      <div class="card">
        <div class="card-top">
          <div class="card-header">
            <div class="card-title">256-Game Match vs 16T Egaroucid 7.8.2 L20</div>
            <div class="card-meta">50% = parity</div>
          </div>

          <div class="bar-rows">
            <!-- Bar 1: Aoi-64 OX25n_soup -->
            <div class="metric-row">
              <div class="metric-row-top">
                <div class="metric-label">Aoi-64 OX25n_soup (Gate 45)</div>
                <div class="metric-val cyan">56.64%</div>
              </div>
              <div class="bar-track">
                <div class="bar-fill cyan-grad" style="width: 56.64%;"></div>
                <div class="tick-parity"></div>
                <div class="tick-orange" style="left: 53.12%;"></div>
              </div>
              <div class="metric-sub">
                <span>113W &middot; 64D &middot; 79L (256g, +46.4 Elo, +34 net)</span>
                <span>54.71 vs 58.39 ms (93.7% clk)</span>
              </div>
            </div>

            <!-- Bar 2: Mars v4 -->
            <div class="metric-row">
              <div class="metric-row-top">
                <div class="metric-label">Mars v4 (published README)</div>
                <div class="metric-val magenta">53.12%</div>
              </div>
              <div class="bar-track">
                <div class="bar-fill magenta-grad" style="width: 53.12%;"></div>
                <div class="tick-parity"></div>
              </div>
              <div class="metric-sub">
                <span>120W &middot; 32D &middot; 104L (256g, +21.7 Elo, +16 net)</span>
                <span>32.21 vs 33.98 ms (94.8% clk)</span>
              </div>
            </div>
          </div>
        </div>

        <div>
          <div class="right-legend">
            <span>Aoi-64 vs 4T 7.8.2 (100g): <span class="hl-cyan">58.50%</span> (+59.6 Elo, 83.6% clk)</span>
            <span class="legend-right"><span class="orange-swatch"></span>Orange tick = Mars v4 (53.12%)</span>
          </div>
          <div class="card-divider"></div>
          <div class="axis">
            <span class="t0">0%</span>
            <span class="t25">25%</span>
            <span class="t50">50% parity</span>
            <span class="t75">75%</span>
            <span class="t100">100%</span>
          </div>
        </div>
      </div>
    </div>

    <!-- GLOBAL FOOTER -->
    <div class="footer-wrap">
      <div class="footer-rule"></div>
      <div class="footer">
        <div class="footer-left">RX 9070 XT native RDNA4 HIP/LDS + 3D V-Cache MCTS + 16T AVX-512 solver &middot; Mars v4 stats: evaccorp/MarsMV4 README</div>
        <div class="footer-right">Aoi-64 &middot; OX25n_soup</div>
      </div>
    </div>
  </div>
</body>
</html>
"""


def main():
    assert "8.0.0" not in HTML and "Egaroucid 8" not in HTML and "NNUE" not in HTML, "Egaroucid 8.0 must NOT appear anywhere!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(HTML, encoding="utf-8")

    browser = shutil.which("chromium") or shutil.which("google-chrome-stable")
    if not browser:
        raise RuntimeError("No chromium/google-chrome-stable binary found!")

    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--window-size=2400,1350",
        f"--screenshot={PNG_V45}",
        HTML_PATH.as_uri(),
    ]
    subprocess.run(cmd, check=True)

    # Verify exact PNG dimensions from IHDR chunk
    with open(PNG_V45, "rb") as f:
        hdr = f.read(24)
    assert hdr[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature"
    w, h = struct.unpack(">II", hdr[16:24])
    sz = os.path.getsize(PNG_V45)
    print(f"OK: {PNG_V45} ({w}x{h}, {sz:,} bytes)")
    assert (w, h) == (2400, 1350), f"Expected 2400x1350, got {w}x{h}"


if __name__ == "__main__":
    main()
