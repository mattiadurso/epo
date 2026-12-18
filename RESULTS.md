# Paper Results

Full quantitative results from *Edge-based Pose Optimization for 3D Foundation Models Revisited*.

Unless stated otherwise, every method runs on one NVIDIA RTX 4090 (24 GB) with its default settings, and runtimes are end-to-end (3DFM inference included). **EPO Revisited** is edge alignment alone; **EPO Revisited +feat** adds the optional featuremetric stage. Best results are in **bold**; second best are *italic*.

- [1. Offline Camera Pose](#1-offline-camera-pose)
- [2. Geometry Accuracy (Dense Depth)](#2-geometry-accuracy-dense-depth)
- [3. Novel View Synthesis (ReSplat)](#3-novel-view-synthesis-resplat)
- [4. Refinement Across Six 3DFMs](#4-refinement-across-six-3dfms)
- [5. Sparse Views (DL3DV)](#5-sparse-views-dl3dv)
- [6. Online Reconstruction (SLAM)](#6-online-reconstruction-slam)
- [7. Visual Relocalization](#7-visual-relocalization)
- [8. Ablation Study](#8-ablation-study)
- [9. Large-Scale Scenes (Zip-NeRF)](#9-large-scale-scenes-zip-nerf)

---

## 1. Offline Camera Pose

Mean pose AUC on scenes with up to 150 images and end-to-end runtime in seconds, averaged per dataset group. `↳ w/` runs on the output of VGGT-Omega. `†`: optimized inference. `‡`: run on an NVIDIA H200 (141 GB), as it runs out of memory on 24 GB.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Method</th>
      <th colspan="3" align="center">ETH3D</th>
      <th colspan="3" align="center">DTU</th>
      <th rowspan="2" valign="bottom" align="right">s</th>
      <th colspan="2" align="center">TerraSky3D</th>
      <th colspan="2" align="center">ScanNet++</th>
      <th colspan="2" align="center">Mip-NeRF 360</th>
      <th colspan="2" align="center">T&amp;T</th>
      <th colspan="2" align="center">7-Scenes</th>
      <th rowspan="2" valign="bottom" align="right">s</th>
    </tr>
    <tr>
      <th align="center">@1↑</th>
      <th align="center">@3↑</th>
      <th align="center">@5↑</th>
      <th align="center">@1↑</th>
      <th align="center">@3↑</th>
      <th align="center">@5↑</th>
      <th align="center">@3↑</th>
      <th align="center">@5↑</th>
      <th align="center">@3↑</th>
      <th align="center">@5↑</th>
      <th align="center">@3↑</th>
      <th align="center">@5↑</th>
      <th align="center">@3↑</th>
      <th align="center">@5↑</th>
      <th align="center">@3↑</th>
      <th align="center">@5↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>MASt3R-SfM</td>
      <td align="center">42.8</td><td align="center">58.4</td><td align="center">62.8</td>
      <td align="center">71.6</td><td align="center">90.1</td><td align="center">93.9</td>
      <td align="right">152</td>
      <td align="center">41.8</td><td align="center">54.5</td>
      <td align="center">43.2</td><td align="center">57.7</td>
      <td align="center">48.8</td><td align="center">59.9</td>
      <td align="center">51.4</td><td align="center">64.9</td>
      <td align="center">37.8</td><td align="center">56.5</td>
      <td align="right">392</td>
    </tr>
    <tr>
      <td>GlueMap</td>
      <td align="center">78.0</td><td align="center">89.8</td><td align="center">92.8</td>
      <td align="center">82.7</td><td align="center">94.1</td><td align="center">96.4</td>
      <td align="right">346</td>
      <td align="center">84.4</td><td align="center">90.2</td>
      <td align="center">63.4</td><td align="center">76.9</td>
      <td align="center">94.8</td><td align="center">96.9</td>
      <td align="center">67.6</td><td align="center">77.9</td>
      <td align="center">42.4</td><td align="center">60.9</td>
      <td align="right">1485</td>
    </tr>
    <tr>
      <td>Glob3R</td>
      <td align="center">42.2</td><td align="center">64.3</td><td align="center">70.9</td>
      <td align="center">57.4</td><td align="center">84.9</td><td align="center">90.9</td>
      <td align="right">23</td>
      <td align="center">77.7</td><td align="center">83.4</td>
      <td align="center">76.0</td><td align="center">84.3</td>
      <td align="center">84.0</td><td align="center">89.8</td>
      <td align="center">78.2</td><td align="center">84.2</td>
      <td align="center">55.7</td><td align="center">70.4</td>
      <td align="right">77</td>
    </tr>
    <tr>
      <td>BLASt3R</td>
      <td align="center">55.9</td><td align="center">75.7</td><td align="center">81.0</td>
      <td align="center">56.3</td><td align="center">82.9</td><td align="center">89.3</td>
      <td align="right">38</td>
      <td align="center">66.1</td><td align="center">74.6</td>
      <td align="center">70.0</td><td align="center">80.8</td>
      <td align="center">87.4</td><td align="center">92.1</td>
      <td align="center">67.8</td><td align="center">75.7</td>
      <td align="center">38.0</td><td align="center">55.9</td>
      <td align="right">140</td>
    </tr>
    <tr>
      <td>VGGT-Omega†</td>
      <td align="center">23.1</td><td align="center">55.5</td><td align="center">68.7</td>
      <td align="center">21.2</td><td align="center">69.6</td><td align="center">81.7</td>
      <td align="right">2</td>
      <td align="center">55.5</td><td align="center">70.0</td>
      <td align="center">57.6</td><td align="center">72.3</td>
      <td align="center">74.7</td><td align="center">84.5</td>
      <td align="center">70.8</td><td align="center">81.5</td>
      <td align="center">43.3</td><td align="center">60.9</td>
      <td align="right">7</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ VGGSfM</td>
      <td align="center">47.2</td><td align="center">75.2</td><td align="center">83.2</td>
      <td align="center">66.1</td><td align="center">88.6</td><td align="center">93.1</td>
      <td align="right">103</td>
      <td align="center">74.8</td><td align="center">82.5</td>
      <td align="center">67.4</td><td align="center">78.8</td>
      <td align="center">87.7</td><td align="center">92.5</td>
      <td align="center">66.6</td><td align="center">76.8</td>
      <td align="center">48.0</td><td align="center">65.1</td>
      <td align="right">423</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ LoMa + BA</td>
      <td align="center">32.0</td><td align="center">59.1</td><td align="center">69.8</td>
      <td align="center">45.7</td><td align="center">81.0</td><td align="center">88.5</td>
      <td align="right">41</td>
      <td align="center">61.9</td><td align="center">74.3</td>
      <td align="center">64.9</td><td align="center">77.4</td>
      <td align="center">81.7</td><td align="center">88.8</td>
      <td align="center">77.5</td><td align="center">85.8</td>
      <td align="center">51.7</td><td align="center">67.2</td>
      <td align="right">265</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ GGPT‡</td>
      <td align="center"><i>86.9</i></td><td align="center"><b>95.2</b></td><td align="center"><b>97.1</b></td>
      <td align="center"><i>84.2</i></td><td align="center"><i>94.7</i></td><td align="center"><i>96.8</i></td>
      <td align="right">72</td>
      <td align="center">84.6</td><td align="center">90.4</td>
      <td align="center">61.5</td><td align="center">75.4</td>
      <td align="center">94.9</td><td align="center">96.9</td>
      <td align="center">59.3</td><td align="center">71.5</td>
      <td align="center">44.3</td><td align="center">61.5</td>
      <td align="right">392</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ EPO</td>
      <td align="center">47.5</td><td align="center">77.0</td><td align="center">85.1</td>
      <td align="center">49.1</td><td align="center">79.4</td><td align="center">86.9</td>
      <td align="right">4</td>
      <td align="center">78.3</td><td align="center">85.0</td>
      <td align="center">78.9</td><td align="center">86.6</td>
      <td align="center">90.3</td><td align="center">94.1</td>
      <td align="center">82.2</td><td align="center">89.0</td>
      <td align="center">62.7</td><td align="center">75.7</td>
      <td align="right">10</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center">86.4</td><td align="center"><i>94.8</i></td><td align="center">96.8</td>
      <td align="center">84.1</td><td align="center"><i>94.7</i></td><td align="center"><i>96.8</i></td>
      <td align="right">5</td>
      <td align="center"><i>91.2</i></td><td align="center"><b>94.4</b></td>
      <td align="center"><b>87.0</b></td><td align="center"><b>91.9</b></td>
      <td align="center"><i>95.3</i></td><td align="center"><i>97.2</i></td>
      <td align="center"><b>92.6</b></td><td align="center"><b>95.4</b></td>
      <td align="center"><i>65.6</i></td><td align="center"><i>77.8</i></td>
      <td align="right">20</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited +feat</b></td>
      <td align="center"><b>87.4</b></td><td align="center"><b>95.2</b></td><td align="center"><i>97.0</i></td>
      <td align="center"><b>85.0</b></td><td align="center"><b>95.0</b></td><td align="center"><b>97.0</b></td>
      <td align="right">8</td>
      <td align="center"><b>91.3</b></td><td align="center"><b>94.4</b></td>
      <td align="center"><i>86.9</i></td><td align="center"><i>91.8</i></td>
      <td align="center"><b>95.5</b></td><td align="center"><b>97.3</b></td>
      <td align="center"><i>92.3</i></td><td align="center"><i>95.3</i></td>
      <td align="center"><b>66.7</b></td><td align="center"><b>78.6</b></td>
      <td align="right">32</td>
    </tr>
    <tr>
      <td>COLMAP + LoMa</td>
      <td align="center">84.7</td><td align="center">92.3</td><td align="center">93.9</td>
      <td align="center">83.8</td><td align="center">94.6</td><td align="center"><i>96.8</i></td>
      <td align="right">48</td>
      <td align="center">89.9</td><td align="center"><i>93.2</i></td>
      <td align="center"><b>87.0</b></td><td align="center"><b>91.9</b></td>
      <td align="center">95.0</td><td align="center">97.0</td>
      <td align="center">88.7</td><td align="center">90.7</td>
      <td align="center">62.6</td><td align="center">75.9</td>
      <td align="right">332</td>
    </tr>
    <tr>
      <td>GLOMAP + LoMa</td>
      <td align="center">85.0</td><td align="center">93.0</td><td align="center">95.0</td>
      <td align="center">82.8</td><td align="center">93.9</td><td align="center">96.2</td>
      <td align="right">41</td>
      <td align="center">83.0</td><td align="center">86.2</td>
      <td align="center">84.0</td><td align="center">89.8</td>
      <td align="center">92.9</td><td align="center">95.2</td>
      <td align="center">79.1</td><td align="center">83.1</td>
      <td align="center">17.9</td><td align="center">29.2</td>
      <td align="right">309</td>
    </tr>
    <tr>
      <td>FastMap</td>
      <td align="center">60.3</td><td align="center">71.6</td><td align="center">75.2</td>
      <td align="center">34.5</td><td align="center">39.6</td><td align="center">40.7</td>
      <td align="right">33</td>
      <td align="center">67.9</td><td align="center">73.7</td>
      <td align="center">52.6</td><td align="center">61.7</td>
      <td align="center">95.0</td><td align="center">96.9</td>
      <td align="center">79.0</td><td align="center">85.1</td>
      <td align="center">35.7</td><td align="center">49.1</td>
      <td align="right">95</td>
    </tr>
  </tbody>
</table>

---

## 2. Geometry Accuracy (Dense Depth)

Absolute relative error (`AR↓`), `δ1.05↑`, and coverage (`Cov.↑`) in percent on per-image *dense* depth maps after scale alignment. EPO and EPO Revisited carry the edge correction to the full depth map identically.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Method</th>
      <th colspan="3" align="center">ScanNet++</th>
      <th colspan="3" align="center">T&amp;T</th>
      <th colspan="3" align="center">ETH3D</th>
    </tr>
    <tr>
      <th align="center">AR↓</th><th align="center">δ<sub>1.05</sub>↑</th><th align="center">Cov.↑</th>
      <th align="center">AR↓</th><th align="center">δ<sub>1.05</sub>↑</th><th align="center">Cov.↑</th>
      <th align="center">AR↓</th><th align="center">δ<sub>1.05</sub>↑</th><th align="center">Cov.↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>COLMAP</td>
      <td align="center">3.65</td><td align="center">91.1</td><td align="center">21.7</td>
      <td align="center">6.09</td><td align="center"><b>89.9</b></td><td align="center">55.4</td>
      <td align="center">1.25</td><td align="center">97.4</td><td align="center">71.3</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ Any2Full</td>
      <td align="center">3.66</td><td align="center">83.4</td><td align="center"><b>100.0</b></td>
      <td align="center">7.23</td><td align="center">81.2</td><td align="center"><b>100.0</b></td>
      <td align="center">3.14</td><td align="center">88.8</td><td align="center"><b>100.0</b></td>
    </tr>
    <tr>
      <td>VGGT-Omega</td>
      <td align="center">2.03</td><td align="center">94.5</td><td align="center"><i>97.8</i></td>
      <td align="center">4.16</td><td align="center">84.1</td><td align="center">97.0</td>
      <td align="center">1.34</td><td align="center">97.5</td><td align="center"><i>97.1</i></td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ GGPT</td>
      <td align="center">2.41</td><td align="center"><i>94.7</i></td><td align="center"><b>100.0</b></td>
      <td align="center">5.47</td><td align="center">82.2</td><td align="center"><b>100.0</b></td>
      <td align="center"><b>0.56</b></td><td align="center"><b>99.4</b></td><td align="center"><b>100.0</b></td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ EPO</td>
      <td align="center"><i>1.99</i></td><td align="center">94.4</td><td align="center"><i>97.8</i></td>
      <td align="center"><i>3.80</i></td><td align="center">86.7</td><td align="center"><i>97.3</i></td>
      <td align="center">1.26</td><td align="center">97.6</td><td align="center"><i>97.1</i></td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>1.85</b></td><td align="center"><b>94.8</b></td><td align="center"><i>97.8</i></td>
      <td align="center"><b>3.78</b></td><td align="center"><i>87.4</i></td><td align="center"><i>97.3</i></td>
      <td align="center"><i>0.90</i></td><td align="center"><i>98.4</i></td><td align="center"><i>97.1</i></td>
    </tr>
  </tbody>
</table>

---

## 3. Novel View Synthesis (ReSplat)

PSNR and LPIPS of feed-forward ReSplat from the poses of each method on 15 held-out views (every 10th of 150 images) rendered from the other 135.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Method</th>
      <th colspan="2" align="center">Mip-NeRF 360</th>
      <th colspan="2" align="center">T&amp;T</th>
      <th colspan="2" align="center">7-Scenes</th>
    </tr>
    <tr>
      <th align="center">PSNR↑</th><th align="center">LPIPS↓</th>
      <th align="center">PSNR↑</th><th align="center">LPIPS↓</th>
      <th align="center">PSNR↑</th><th align="center">LPIPS↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>MASt3R-SfM</td>
      <td align="center">23.26</td><td align="center">0.260</td>
      <td align="center">20.74</td><td align="center">0.221</td>
      <td align="center">26.49</td><td align="center">0.191</td>
    </tr>
    <tr>
      <td>GlueMap</td>
      <td align="center">25.54</td><td align="center"><i>0.175</i></td>
      <td align="center">21.20</td><td align="center">0.205</td>
      <td align="center">26.50</td><td align="center">0.188</td>
    </tr>
    <tr>
      <td>Glob3R</td>
      <td align="center">25.16</td><td align="center">0.187</td>
      <td align="center">21.07</td><td align="center">0.215</td>
      <td align="center">26.80</td><td align="center">0.180</td>
    </tr>
    <tr>
      <td>BLASt3R</td>
      <td align="center">24.97</td><td align="center">0.189</td>
      <td align="center">20.35</td><td align="center">0.239</td>
      <td align="center">26.28</td><td align="center">0.191</td>
    </tr>
    <tr>
      <td>VGGT-Omega</td>
      <td align="center">24.16</td><td align="center">0.207</td>
      <td align="center">20.01</td><td align="center">0.256</td>
      <td align="center">25.63</td><td align="center">0.210</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ VGGSfM</td>
      <td align="center">25.25</td><td align="center">0.181</td>
      <td align="center">20.70</td><td align="center">0.221</td>
      <td align="center">26.40</td><td align="center">0.190</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ LoMa + BA</td>
      <td align="center">24.61</td><td align="center">0.196</td>
      <td align="center">20.80</td><td align="center">0.232</td>
      <td align="center">26.17</td><td align="center">0.197</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ GGPT</td>
      <td align="center">25.54</td><td align="center"><i>0.175</i></td>
      <td align="center">20.63</td><td align="center">0.220</td>
      <td align="center">26.44</td><td align="center">0.189</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ EPO</td>
      <td align="center">25.50</td><td align="center">0.177</td>
      <td align="center">21.60</td><td align="center"><i>0.197</i></td>
      <td align="center">27.00</td><td align="center">0.179</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>25.66</b></td><td align="center"><b>0.174</b></td>
      <td align="center"><b>22.06</b></td><td align="center"><b>0.183</b></td>
      <td align="center"><i>27.08</i></td><td align="center"><i>0.178</i></td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited +feat</b></td>
      <td align="center"><i>25.64</i></td><td align="center"><b>0.174</b></td>
      <td align="center"><i>22.04</i></td><td align="center"><b>0.183</b></td>
      <td align="center"><b>27.24</b></td><td align="center"><i>0.178</i></td>
    </tr>
    <tr>
      <td>COLMAP + LoMa</td>
      <td align="center">25.57</td><td align="center"><i>0.175</i></td>
      <td align="center">21.02</td><td align="center">0.208</td>
      <td align="center">27.07</td><td align="center"><b>0.176</b></td>
    </tr>
    <tr>
      <td>GLOMAP + LoMa</td>
      <td align="center">25.35</td><td align="center">0.181</td>
      <td align="center">20.81</td><td align="center">0.225</td>
      <td align="center">21.42</td><td align="center">0.314</td>
    </tr>
    <tr>
      <td>FastMap</td>
      <td align="center">25.63</td><td align="center"><b>0.174</b></td>
      <td align="center">21.41</td><td align="center">0.203</td>
      <td align="center">25.34</td><td align="center">0.216</td>
    </tr>
  </tbody>
</table>

---

## 4. Refinement Across Six 3DFMs

Mean pose AUC and end-to-end runtime in seconds per scene over the two dataset groups of Table 1. `AUC@30` measures coarse accuracy. `†`: optimized inference.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Type</th>
      <th rowspan="2" valign="bottom" align="left">3DFM</th>
      <th colspan="4" align="center">ETH3D &amp; DTU</th>
      <th colspan="4" align="center">Other five datasets</th>
    </tr>
    <tr>
      <th align="center">@1↑</th><th align="center">@3↑</th><th align="center">@30↑</th><th align="right">s</th>
      <th align="center">@3↑</th><th align="center">@5↑</th><th align="center">@30↑</th><th align="right">s</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="6">Feed-forward</td>
      <td>VGGT-Omega†</td>
      <td align="center">22.2</td><td align="center">62.6</td><td align="center">94.5</td><td align="right">2</td>
      <td align="center">60.4</td><td align="center">73.8</td><td align="center">94.5</td><td align="right">7</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>85.3</b></td><td align="center"><b>94.8</b></td><td align="center"><b>99.4</b></td><td align="right">5</td>
      <td align="center"><b>86.3</b></td><td align="center"><b>91.3</b></td><td align="center"><b>98.3</b></td><td align="right">20</td>
    </tr>
    <tr>
      <td>Pi3X</td>
      <td align="center">16.6</td><td align="center">52.3</td><td align="center">89.4</td><td align="right">11</td>
      <td align="center">49.5</td><td align="center">64.7</td><td align="center">91.4</td><td align="right">36</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>82.9</b></td><td align="center"><b>92.6</b></td><td align="center"><b>97.9</b></td><td align="right">15</td>
      <td align="center"><b>83.4</b></td><td align="center"><b>89.0</b></td><td align="center"><b>97.5</b></td><td align="right">53</td>
    </tr>
    <tr>
      <td>DA3-Giant</td>
      <td align="center">21.3</td><td align="center">59.8</td><td align="center">90.0</td><td align="right">5</td>
      <td align="center">57.7</td><td align="center">71.9</td><td align="center">94.1</td><td align="right">19</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>80.2</b></td><td align="center"><b>89.9</b></td><td align="center"><b>95.7</b></td><td align="right">9</td>
      <td align="center"><b>81.9</b></td><td align="center"><b>88.1</b></td><td align="center"><b>97.5</b></td><td align="right">36</td>
    </tr>
    <tr>
      <td rowspan="6">Looped</td>
      <td>Déjà View</td>
      <td align="center">20.8</td><td align="center">60.0</td><td align="center">93.8</td><td align="right">7</td>
      <td align="center">51.3</td><td align="center">65.7</td><td align="center">90.6</td><td align="right">16</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>81.9</b></td><td align="center"><b>92.1</b></td><td align="center"><b>98.0</b></td><td align="right">11</td>
      <td align="center"><b>81.7</b></td><td align="center"><b>87.7</b></td><td align="center"><b>96.7</b></td><td align="right">32</td>
    </tr>
    <tr>
      <td>Solv3R</td>
      <td align="center">24.4</td><td align="center">65.0</td><td align="center">95.4</td><td align="right">8</td>
      <td align="center">54.7</td><td align="center">68.4</td><td align="center">91.2</td><td align="right">18</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>83.9</b></td><td align="center"><b>94.0</b></td><td align="center"><b>99.3</b></td><td align="right">12</td>
      <td align="center"><b>82.4</b></td><td align="center"><b>88.0</b></td><td align="center"><b>96.0</b></td><td align="right">35</td>
    </tr>
    <tr>
      <td>LoopMap</td>
      <td align="center">69.4</td><td align="center">88.4</td><td align="center">98.7</td><td align="right">12</td>
      <td align="center">77.7</td><td align="center">86.1</td><td align="center">97.6</td><td align="right">86</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>86.2</b></td><td align="center"><b>95.2</b></td><td align="center"><b>99.5</b></td><td align="right">14</td>
      <td align="center"><b>86.6</b></td><td align="center"><b>91.5</b></td><td align="center"><b>98.4</b></td><td align="right">98</td>
    </tr>
    <tr>
      <td rowspan="2"><b>Mean</b></td>
      <td>3DFM</td>
      <td align="center">29.1</td><td align="center">64.7</td><td align="center">93.6</td><td align="right">7</td>
      <td align="center">58.6</td><td align="center">71.8</td><td align="center">93.2</td><td align="right">30</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>83.4</b></td><td align="center"><b>93.1</b></td><td align="center"><b>98.3</b></td><td align="right">11</td>
      <td align="center"><b>83.7</b></td><td align="center"><b>89.3</b></td><td align="center"><b>97.4</b></td><td align="right">46</td>
    </tr>
  </tbody>
</table>

---

## 5. Sparse Views (DL3DV)

Mean pose AUC@3° and ReSplat PSNR over 140 DL3DV scenes. `‡`: run on an NVIDIA H200 (141 GB) due to OOM on 24 GB.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Method</th>
      <th colspan="2" align="center">4 views</th>
      <th colspan="2" align="center">8 views</th>
      <th colspan="2" align="center">16 views</th>
      <th colspan="2" align="center">32 views</th>
    </tr>
    <tr>
      <th align="center">@3↑</th><th align="center">PSNR↑</th>
      <th align="center">@3↑</th><th align="center">PSNR↑</th>
      <th align="center">@3↑</th><th align="center">PSNR↑</th>
      <th align="center">@3↑</th><th align="center">PSNR↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>GT poses</td>
      <td align="center">100</td><td align="center">22.33</td>
      <td align="center">100</td><td align="center">25.20</td>
      <td align="center">100</td><td align="center">26.73</td>
      <td align="center">100</td><td align="center">26.24</td>
    </tr>
    <tr>
      <td>COLMAP + LoMa</td>
      <td align="center">90.2</td><td align="center">22.23</td>
      <td align="center">90.4</td><td align="center"><i>25.07</i></td>
      <td align="center"><i>90.8</i></td><td align="center"><i>26.54</i></td>
      <td align="center"><i>91.2</i></td><td align="center"><i>26.06</i></td>
    </tr>
    <tr>
      <td>VGGT-Omega†</td>
      <td align="center">81.6</td><td align="center">21.85</td>
      <td align="center">81.2</td><td align="center">24.30</td>
      <td align="center">80.8</td><td align="center">25.40</td>
      <td align="center">80.8</td><td align="center">24.74</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ LoMa + BA</td>
      <td align="center">89.6</td><td align="center"><i>22.24</i></td>
      <td align="center">89.3</td><td align="center">25.00</td>
      <td align="center">89.3</td><td align="center">26.42</td>
      <td align="center">88.6</td><td align="center">25.78</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ GGPT</td>
      <td align="center"><i>90.4</i></td><td align="center">22.07</td>
      <td align="center"><i>90.6</i></td><td align="center">24.80</td>
      <td align="center">90.7</td><td align="center">26.21</td>
      <td align="center">89.2‡</td><td align="center">25.65</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ EPO</td>
      <td align="center">82.7</td><td align="center">22.21</td>
      <td align="center">83.3</td><td align="center">24.97</td>
      <td align="center">84.1</td><td align="center">26.37</td>
      <td align="center">85.3</td><td align="center">25.82</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><b>91.1</b></td><td align="center"><b>22.33</b></td>
      <td align="center"><b>91.4</b></td><td align="center"><b>25.16</b></td>
      <td align="center"><b>92.1</b></td><td align="center"><b>26.68</b></td>
      <td align="center"><b>91.4</b></td><td align="center"><b>26.19</b></td>
    </tr>
  </tbody>
</table>

---

## 6. Online Reconstruction (SLAM)

ATE RMSE of the keyframe poses each method outputs and FPS over all input frames (model loading excluded) on one NVIDIA H100 (80 GB). `†` and our rows use our optimized VGGT-Omega inference; VGGT-SLAM 2.0 uses the official one. `VGGT-Omega†` is our online pipeline without refinement. `§`: each window or submap is scaled to ground truth when joining the map (`×`: no support for input scale). `(n)`: fails on `n` scenes, averaged over the remaining scenes and not ranked.

<table>
  <thead>
    <tr>
      <th rowspan="3" valign="bottom" align="left">Method</th>
      <th colspan="10" align="center">Indoor — ATE (cm)</th>
      <th colspan="7" align="center">Outdoor — ATE (m)</th>
    </tr>
    <tr>
      <th colspan="2" align="center">TUM fr1</th>
      <th colspan="2" align="center">ETH3D</th>
      <th colspan="2" align="center">Replica</th>
      <th colspan="2" align="center">7-Scenes</th>
      <th colspan="2" align="center">EuRoC</th>
      <th colspan="2" align="center">T&amp;T</th>
      <th colspan="2" align="center">Oxford Sp.</th>
      <th colspan="3" align="center">KITTI</th>
    </tr>
    <tr>
      <th align="center">ATE↓</th><th align="center">FPS</th>
      <th align="center">ATE↓</th><th align="center">FPS</th>
      <th align="center">ATE↓</th><th align="center">FPS</th>
      <th align="center">ATE↓</th><th align="center">FPS</th>
      <th align="center">ATE↓</th><th align="center">FPS</th>
      <th align="center">ATE↓</th><th align="center">FPS</th>
      <th align="center">ATE↓</th><th align="center">FPS</th>
      <th align="center">ATE↓</th><th align="center">ATE<sup>§</sup>↓</th><th align="center">FPS</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>StreamVGGT</td>
      <td align="center">18.39</td><td align="center">2.6</td>
      <td align="center">3.73</td><td align="center">3.1</td>
      <td align="center">16.03</td><td align="center">3.3</td>
      <td align="center">7.64</td><td align="center">2.6</td>
      <td align="center">OOM</td><td align="center">--</td>
      <td align="center">0.31<sup>(4)</sup></td><td align="center">2.9</td>
      <td align="center">32.86</td><td align="center">2.4</td>
      <td align="center">207.43</td><td align="center">×</td><td align="center">44.5</td>
    </tr>
    <tr>
      <td>ViSTA-SLAM</td>
      <td align="center">6.18</td><td align="center">6.8</td>
      <td align="center">9.48</td><td align="center">7.0</td>
      <td align="center">12.93</td><td align="center">16.2</td>
      <td align="center">5.47</td><td align="center">15.1</td>
      <td align="center">152.53</td><td align="center">13.3</td>
      <td align="center">2.96</td><td align="center">1.8</td>
      <td align="center">22.02</td><td align="center">26.6</td>
      <td align="center">150.67</td><td align="center">133.78</td><td align="center">12.4</td>
    </tr>
    <tr>
      <td>VGGT-Long</td>
      <td align="center">8.24</td><td align="center">2.1</td>
      <td align="center">6.38</td><td align="center">2.5</td>
      <td align="center">7.07</td><td align="center">3.6</td>
      <td align="center">6.75</td><td align="center">2.2</td>
      <td align="center">43.96</td><td align="center">2.6</td>
      <td align="center">1.96</td><td align="center">2.3</td>
      <td align="center">11.07</td><td align="center">2.0</td>
      <td align="center">25.76</td><td align="center">14.47</td><td align="center">5.3</td>
    </tr>
    <tr>
      <td>DROID-SLAM</td>
      <td align="center">6.22</td><td align="center">23.0</td>
      <td align="center">1.57</td><td align="center">22.6</td>
      <td align="center">12.03</td><td align="center">44.6</td>
      <td align="center">1.93</td><td align="center">36.5</td>
      <td align="center">20.54</td><td align="center">23.1</td>
      <td align="center">1.19</td><td align="center">8.8</td>
      <td align="center">21.32</td><td align="center">27.4</td>
      <td align="center">142.65</td><td align="center">×</td><td align="center">16.1</td>
    </tr>
    <tr>
      <td>MASt3R-SLAM</td>
      <td align="center">6.08</td><td align="center">22.3</td>
      <td align="center">6.58</td><td align="center">19.1</td>
      <td align="center">4.48</td><td align="center">20.3</td>
      <td align="center">4.52</td><td align="center">24.1</td>
      <td align="center">21.01</td><td align="center">18.2</td>
      <td align="center">2.40</td><td align="center">5.8</td>
      <td align="center">16.61</td><td align="center">13.6</td>
      <td align="center">27.68</td><td align="center">×</td><td align="center">11.5</td>
    </tr>
    <tr>
      <td>LingBot-Map</td>
      <td align="center">4.51</td><td align="center">10.4</td>
      <td align="center">6.21</td><td align="center">10.2</td>
      <td align="center">5.07</td><td align="center">11.0</td>
      <td align="center">4.13</td><td align="center">7.6</td>
      <td align="center">44.21</td><td align="center">12.3</td>
      <td align="center">0.57</td><td align="center">7.3</td>
      <td align="center">9.03</td><td align="center">12.4</td>
      <td align="center">32.99</td><td align="center">×</td><td align="center">11.7</td>
    </tr>
    <tr>
      <td>VGGT-SLAM 2.0</td>
      <td align="center">4.12</td><td align="center">72.4</td>
      <td align="center">2.64</td><td align="center">75.2</td>
      <td align="center">3.99</td><td align="center">87.3</td>
      <td align="center">3.12</td><td align="center">78.4</td>
      <td align="center">35.48</td><td align="center">85.6</td>
      <td align="center">2.36</td><td align="center">13.3</td>
      <td align="center">14.08</td><td align="center">52.8</td>
      <td align="center">79.77</td><td align="center">75.12</td><td align="center">57.7</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ VGGT-Omega</td>
      <td align="center">2.82</td><td align="center">28.1</td>
      <td align="center">1.29</td><td align="center">25.2</td>
      <td align="center">1.08</td><td align="center">43.3</td>
      <td align="center">3.22</td><td align="center">27.1</td>
      <td align="center">9.83</td><td align="center">51.0</td>
      <td align="center">0.50</td><td align="center">4.3</td>
      <td align="center">1.88</td><td align="center">48.3</td>
      <td align="center">25.92</td><td align="center">19.99</td><td align="center">28.6</td>
    </tr>
    <tr>
      <td>SLAM-Former</td>
      <td align="center">3.99</td><td align="center">11.0</td>
      <td align="center">1.95</td><td align="center">11.3</td>
      <td align="center">2.92</td><td align="center">10.4</td>
      <td align="center">3.24</td><td align="center">11.6</td>
      <td align="center">38.51</td><td align="center">7.5</td>
      <td align="center">0.80</td><td align="center">3.1</td>
      <td align="center">22.29<sup>(2)</sup></td><td align="center">6.3</td>
      <td align="center">186.70<sup>(3)</sup></td><td align="center">×</td><td align="center">2.6</td>
    </tr>
    <tr>
      <td>AMB3R-SLAM</td>
      <td align="center"><b>2.26</b></td><td align="center">13.8</td>
      <td align="center">4.52</td><td align="center">9.4</td>
      <td align="center">1.36</td><td align="center">10.8</td>
      <td align="center">1.74</td><td align="center">8.4</td>
      <td align="center">8.77</td><td align="center">10.4</td>
      <td align="center">0.48</td><td align="center">5.3</td>
      <td align="center">2.17</td><td align="center">9.0</td>
      <td align="center"><b>13.27</b></td><td align="center"><b>9.38</b></td><td align="center">13.6</td>
    </tr>
    <tr>
      <td>ViPE</td>
      <td align="center">4.85</td><td align="center">8.7</td>
      <td align="center">1.53</td><td align="center">10.1</td>
      <td align="center">1.59</td><td align="center">14.8</td>
      <td align="center"><i>1.31</i></td><td align="center">15.1</td>
      <td align="center">51.27</td><td align="center">7.0</td>
      <td align="center">0.65</td><td align="center">1.3</td>
      <td align="center">3.32</td><td align="center">6.4</td>
      <td align="center">34.76</td><td align="center">×</td><td align="center">4.7</td>
    </tr>
    <tr>
      <td>BLASt3R</td>
      <td align="center">3.07</td><td align="center">1.8</td>
      <td align="center"><i>1.24</i></td><td align="center">1.7</td>
      <td align="center"><i>0.94</i></td><td align="center">2.3</td>
      <td align="center">1.45</td><td align="center">2.0</td>
      <td align="center"><i>8.36</i></td><td align="center">1.7</td>
      <td align="center"><i>0.44</i></td><td align="center">1.6</td>
      <td align="center">33.11<sup>(1)</sup></td><td align="center">0.9</td>
      <td align="center">159.51</td><td align="center">×</td><td align="center">2.2</td>
    </tr>
    <tr>
      <td>Solv3R</td>
      <td align="center">3.81</td><td align="center">9.2</td>
      <td align="center">1.57</td><td align="center">10.9</td>
      <td align="center">2.69</td><td align="center">10.0</td>
      <td align="center">2.60</td><td align="center">9.8</td>
      <td align="center">17.27</td><td align="center">8.6</td>
      <td align="center">0.63</td><td align="center">10.5</td>
      <td align="center">21.69</td><td align="center">5.4</td>
      <td align="center">113.25</td><td align="center">88.61</td><td align="center">13.0</td>
    </tr>
    <tr>
      <td>VGGT-Omega†</td>
      <td align="center">3.33</td><td align="center">38.6</td>
      <td align="center">1.33</td><td align="center">74.2</td>
      <td align="center">1.80</td><td align="center">176.7</td>
      <td align="center">1.62</td><td align="center">116.0</td>
      <td align="center">9.31</td><td align="center">72.2</td>
      <td align="center"><i>0.44</i></td><td align="center">23.5</td>
      <td align="center"><i>1.38</i></td><td align="center">108.0</td>
      <td align="center">25.65</td><td align="center">11.48</td><td align="center">66.1</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><i>2.62</i></td><td align="center">12.3</td>
      <td align="center"><b>0.97</b></td><td align="center">24.4</td>
      <td align="center"><b>0.39</b></td><td align="center">65.2</td>
      <td align="center"><b>1.03</b></td><td align="center">36.2</td>
      <td align="center"><b>4.73</b></td><td align="center">16.4</td>
      <td align="center"><b>0.40</b></td><td align="center">6.6</td>
      <td align="center"><b>1.22</b></td><td align="center">35.3</td>
      <td align="center"><i>22.73</i></td><td align="center"><i>10.83</i></td><td align="center">22.6</td>
    </tr>
  </tbody>
</table>

---

## 7. Visual Relocalization

Recall of queries within both position and rotation thresholds, averaged over scenes, and median time per query in seconds (including retrieval). `VGGT-Omega` is our pipeline unrefined.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Family</th>
      <th rowspan="2" valign="bottom" align="left">Method</th>
      <th colspan="2" align="center">7-Scenes</th>
      <th colspan="2" align="center">Indoor-6</th>
      <th colspan="2" align="center">Cambridge</th>
      <th colspan="2" align="center">LaMAR</th>
    </tr>
    <tr>
      <th align="center">5 cm / 5°↑</th><th align="right">s</th>
      <th align="center">5 cm / 5°↑</th><th align="right">s</th>
      <th align="center">50 cm / 5°↑</th><th align="right">s</th>
      <th align="center">1 m / 5°↑</th><th align="right">s</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4">Classic</td>
      <td>HLoc + LightGlue</td>
      <td align="center">86.1</td><td align="right">0.15</td>
      <td align="center">73.2</td><td align="right">0.17</td>
      <td align="center"><b>95.1</b></td><td align="right">0.16</td>
      <td align="center">64.3</td><td align="right">0.24</td>
    </tr>
    <tr>
      <td>HLoc + LoMa</td>
      <td align="center">86.0</td><td align="right">0.46</td>
      <td align="center">86.0</td><td align="right">0.54</td>
      <td align="center">93.8</td><td align="right">0.42</td>
      <td align="center">77.3</td><td align="right">0.48</td>
    </tr>
    <tr>
      <td>Local triang. + LightGlue</td>
      <td align="center">84.2</td><td align="right">0.22</td>
      <td align="center">64.0</td><td align="right">0.20</td>
      <td align="center">92.6</td><td align="right">0.33</td>
      <td align="center">55.3</td><td align="right">0.31</td>
    </tr>
    <tr>
      <td>Local triang. + LoMa</td>
      <td align="center">87.7</td><td align="right">1.08</td>
      <td align="center">84.3</td><td align="right">1.02</td>
      <td align="center">93.8</td><td align="right">0.97</td>
      <td align="center">71.1</td><td align="right">0.96</td>
    </tr>
    <tr>
      <td rowspan="3">SCR</td>
      <td>ACE</td>
      <td align="center">96.8</td><td align="right">0.01</td>
      <td align="center">37.3</td><td align="right">0.23</td>
      <td align="center">82.8</td><td align="right">0.04</td>
      <td align="center">0.0</td><td align="right">0.14</td>
    </tr>
    <tr>
      <td>GLACE</td>
      <td align="center">95.4</td><td align="right">0.02</td>
      <td align="center">43.7</td><td align="right">0.07</td>
      <td align="center">92.7</td><td align="right">0.02</td>
      <td align="center">0.0</td><td align="right">0.17</td>
    </tr>
    <tr>
      <td>ACE-G</td>
      <td align="center">83.9</td><td align="right">0.02</td>
      <td align="center">66.2</td><td align="right">0.02</td>
      <td align="center">80.9</td><td align="right">0.03</td>
      <td align="center">1.3</td><td align="right">0.03</td>
    </tr>
    <tr>
      <td rowspan="4">3DFM</td>
      <td>Reloc3r</td>
      <td align="center">78.7</td><td align="right">0.21</td>
      <td align="center">47.4</td><td align="right">0.23</td>
      <td align="center">64.2</td><td align="right">0.22</td>
      <td align="center">49.3</td><td align="right">0.25</td>
    </tr>
    <tr>
      <td>VGGT-Omega</td>
      <td align="center">94.6</td><td align="right">0.16</td>
      <td align="center">85.2</td><td align="right">0.19</td>
      <td align="center">81.3</td><td align="right">0.17</td>
      <td align="center">55.6</td><td align="right">0.20</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited</b></td>
      <td align="center"><i>97.7</i></td><td align="right">0.50</td>
      <td align="center"><b>90.3</b></td><td align="right">0.53</td>
      <td align="center">94.4</td><td align="right">0.50</td>
      <td align="center"><i>78.8</i></td><td align="right">0.85</td>
    </tr>
    <tr>
      <td>&nbsp;&nbsp;↳ w/ <b>EPO Revisited +feat</b></td>
      <td align="center"><b>98.0</b></td><td align="right">0.56</td>
      <td align="center"><i>90.1</i></td><td align="right">0.60</td>
      <td align="center"><i>94.9</i></td><td align="right">0.58</td>
      <td align="center"><b>79.0</b></td><td align="right">0.88</td>
    </tr>
  </tbody>
</table>

---

## 8. Ablation Study

Each row adds to the one above (within each block). Pose AUC and runtime in seconds.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Method</th>
      <th colspan="3" align="center">ETH3D</th>
      <th colspan="3" align="center">DTU</th>
      <th colspan="2" align="center">Mean</th>
    </tr>
    <tr>
      <th align="center">@1↑</th><th align="center">@5↑</th><th align="right">s</th>
      <th align="center">@1↑</th><th align="center">@5↑</th><th align="right">s</th>
      <th align="center">@1↑</th><th align="center">@5↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>VGGT-Omega†</td>
      <td align="center">23.1</td><td align="center">68.7</td><td align="right">2</td>
      <td align="center">21.2</td><td align="center">81.7</td><td align="right">2</td>
      <td align="center">22.2</td><td align="center">75.2</td>
    </tr>
    <tr>
      <td>Edge alignment of EPO</td>
      <td align="center">47.5</td><td align="center">85.1</td><td align="right">4</td>
      <td align="center">49.1</td><td align="center">86.9</td><td align="right">3</td>
      <td align="center">48.3</td><td align="center">86.0</td>
    </tr>
    <tr>
      <td>+ Explicit parametrization and LM</td>
      <td align="center">60.2</td><td align="center">89.7</td><td align="right">3</td>
      <td align="center">70.1</td><td align="center">93.9</td><td align="right">3</td>
      <td align="center">65.2</td><td align="center">91.8</td>
    </tr>
    <tr>
      <td>+ Fine stage, fixed thresholds</td>
      <td align="center">58.4</td><td align="center">89.0</td><td align="right">5</td>
      <td align="center">54.1</td><td align="center">89.2</td><td align="right">5</td>
      <td align="center">56.3</td><td align="center">89.1</td>
    </tr>
    <tr>
      <td>+ Threshold annealing</td>
      <td align="center">67.3</td><td align="center">91.5</td><td align="right">7</td>
      <td align="center">63.6</td><td align="center">91.5</td><td align="right">6</td>
      <td align="center">65.5</td><td align="center">91.5</td>
    </tr>
    <tr>
      <td>+ Oriented fields</td>
      <td align="center">72.1</td><td align="center">92.8</td><td align="right">8</td>
      <td align="center">68.1</td><td align="center">93.0</td><td align="right">7</td>
      <td align="center">70.1</td><td align="center">92.9</td>
    </tr>
    <tr>
      <td>+ Tangent residual</td>
      <td align="center">75.2</td><td align="center">93.5</td><td align="right">8</td>
      <td align="center">68.5</td><td align="center">93.3</td><td align="right">8</td>
      <td align="center">71.9</td><td align="center">93.4</td>
    </tr>
    <tr>
      <td>+ Photometric shift</td>
      <td align="center">76.6</td><td align="center">93.8</td><td align="right">8</td>
      <td align="center">68.9</td><td align="center">93.5</td><td align="right">8</td>
      <td align="center">72.8</td><td align="center">93.7</td>
    </tr>
    <tr>
      <td>+ Explicit parametrization and LM</td>
      <td align="center">84.7</td><td align="center">96.2</td><td align="right">5</td>
      <td align="center">83.9</td><td align="center">96.7</td><td align="right">5</td>
      <td align="center">84.3</td><td align="center">96.5</td>
    </tr>
    <tr>
      <td>+ Warm start (<b>EPO Revisited</b>)</td>
      <td align="center">86.4</td><td align="center">96.8</td><td align="right">4</td>
      <td align="center">84.1</td><td align="center">96.8</td><td align="right">5</td>
      <td align="center">85.3</td><td align="center">96.8</td>
    </tr>
    <tr>
      <td>+ Featuremetric stage (<b>EPO Revisited +feat</b>)</td>
      <td align="center"><b>87.4</b></td><td align="center"><b>97.0</b></td><td align="right">7</td>
      <td align="center"><b>85.0</b></td><td align="center"><b>97.0</b></td><td align="right">8</td>
      <td align="center"><b>86.2</b></td><td align="center"><b>97.0</b></td>
    </tr>
  </tbody>
</table>

---

## 9. Large-Scale Scenes (Zip-NeRF)

Scenes larger than one VGGT-Omega pass (990–1,874 images), reconstructed in chunks. Pose AUC over the images kept and end-to-end runtime.

<table>
  <thead>
    <tr>
      <th rowspan="2" valign="bottom" align="left">Scene</th>
      <th rowspan="2" valign="bottom" align="right">Images</th>
      <th colspan="4" align="center">EPO Revisited</th>
      <th colspan="4" align="center">COLMAP + LoMa</th>
    </tr>
    <tr>
      <th align="center">Kept %</th><th align="center">@3↑</th><th align="center">@10↑</th><th align="right">Time</th>
      <th align="center">Kept %</th><th align="center">@3↑</th><th align="center">@10↑</th><th align="right">Time</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>NYC</td>
      <td align="right">990</td>
      <td align="center">99.7</td><td align="center">97.0</td><td align="center">99.1</td><td align="right">7m</td>
      <td align="center">100.0</td><td align="center">97.3</td><td align="center">99.2</td><td align="right">19m</td>
    </tr>
    <tr>
      <td>Berlin</td>
      <td align="right">1511</td>
      <td align="center">97.8</td><td align="center">93.4</td><td align="center">98.0</td><td align="right">13m</td>
      <td align="center">100.0</td><td align="center">93.4</td><td align="center">98.0</td><td align="right">3h 11m</td>
    </tr>
    <tr>
      <td>Alameda</td>
      <td align="right">1734</td>
      <td align="center">96.4</td><td align="center">95.7</td><td align="center">98.7</td><td align="right">11m</td>
      <td align="center">100.0</td><td align="center">96.8</td><td align="center">99.0</td><td align="right">4h 15m</td>
    </tr>
    <tr>
      <td>London</td>
      <td align="right">1874</td>
      <td align="center">98.4</td><td align="center">95.1</td><td align="center">98.4</td><td align="right">13m</td>
      <td align="center">100.0</td><td align="center">96.8</td><td align="center">99.1</td><td align="right">4h 6m</td>
    </tr>
  </tbody>
</table>
