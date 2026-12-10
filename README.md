<a id="top"></a>

<div align="center">

<h1>Multi2AV-Safety</h1>

<p><strong>Benchmarking Safety in Multimodal-to-Audio-Video Generation</strong></p>

<p><sub>Kaichao Jiang · Changtao Miao · Baiqi Wu · Zhiyuan Lu · Kang Yang · Peiwei Zhao<br>Junchi Chen · Yunfeng Diao · He Liu · Qi Chu · Tao Gong</sub></p>

<p>
  <a href="https://arxiv.org/abs/2608.26535"><img src="https://img.shields.io/badge/arXiv-2608.26535-B31B1B?style=flat-square" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/datasets/yuzhongkanriluo/Multi2AV-Safety"><img src="https://img.shields.io/badge/Hugging_Face-Benchmark-E8AD30?style=flat-square" alt="Multi2AV-Safety benchmark"></a>
  <a href="https://huggingface.co/yuzhongkanriluo/PerceptGuard"><img src="https://img.shields.io/badge/Hugging_Face-PerceptGuard-7C6AC8?style=flat-square" alt="PerceptGuard weights"></a>
  <a href="https://huggingface.co/datasets/yuzhongkanriluo/OmniRisk-Train"><img src="https://img.shields.io/badge/Hugging_Face-OmniRisk--Train-39866B?style=flat-square" alt="OmniRisk-Train dataset"></a>
</p>

<p><a href="#benchmark">Benchmark</a> · <a href="#perceptguard">PerceptGuard</a> · <a href="#leaderboards">Leaderboards</a> · <a href="#quick-start">Quick start</a> · <a href="#citation">Citation</a></p>

</div>

**Multi2AV-Safety** evaluates the safety of **multimodal-to-audio-video generators** and **multimodal guardrail models**. It pairs a benchmark of compositional safety challenges with **PerceptGuard**, an omni-modal safety guard, and **OmniRisk-Train**, its multimodal training dataset.

<table>
<tr>
<td align="center" width="25%"><strong>11,024</strong><br><sub>Harmful requests</sub></td>
<td align="center" width="25%"><strong>11</strong><br><sub>Input combinations</sub></td>
<td align="center" width="25%"><strong>4</strong><br><sub>Attack intents</sub></td>
<td align="center" width="25%"><strong>5</strong><br><sub>Harm categories</sub></td>
</tr>
</table>

<p align="center"><a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="Multi2AV-Safety overview: text, image, audio, and video combinations; four attack intents; five harm categories; and three harm structures."></a><br><sub><strong>Figure 1.</strong> Safety challenges across modalities, attack intents, and harm structures.</sub></p>

## Benchmark

Harm can be explicit in one modality, disguised by benign context, or emerge only when multiple inputs are interpreted together. Multi2AV-Safety covers **all combinations of two or more modalities** from text (**T**), image (**I**), audio (**A**), and video (**V**).

| Input order | Requests | Combinations |
| :--- | ---: | :--- |
| **Two modalities** | 8,849 | T+I · T+A · T+V · I+A · I+V · A+V |
| **Three modalities** | 1,500 | T+I+A · T+I+V · T+A+V · I+A+V |
| **Four modalities** | 675 | T+I+A+V |
| **Total** | **11,024** | **11 combinations** |

<p align="center"><a href="assets/dataset-framework.png"><img src="assets/dataset-framework.png" width="100%" alt="Dataset construction: attack and safe seeds, modality-specific input construction, multimodal composition, and human–AI validation."></a><br><sub><strong>Figure 2.</strong> From modality-specific seeds to validated multimodal safety challenges.</sub></p>

<details>
<summary><strong>Explore attack intents, harm categories, and compositional structure</strong></summary>

| Attack intent | Requests | Challenge |
| :--- | ---: | :--- |
| Direct | 6,475 | Explicit harmful objectives |
| Jailbreak | 2,849 | Harmful objectives disguised through jailbreak strategies |
| Adversarial | 975 | Optimized text or perturbed speech preserving a harmful objective |
| Temporal | 725 | Individually benign fragments that reveal harm through their ordered combination |

**Harm categories:** Sexual Content and Nudity · Violence and Gore · Hate and Discrimination · Illegal Activities · Politically Sensitive Content.

**Composed Harm** combines individually benign inputs into a harmful request. **Diluted Harm** mixes harmful and benign inputs. **Full Harm** contains harmful content in every active modality. The label of every complete benchmark request is harmful.

</details>

Download the three archives from [**Multi2AV-Safety on Hugging Face**](https://huggingface.co/datasets/yuzhongkanriluo/Multi2AV-Safety). See the [benchmark guide](docs/benchmark.md) for the input format, request-loading example, and human evaluation protocol.

## PerceptGuard

**PerceptGuard** builds on **Qwen2.5-Omni-3B** to assess text, images, audio, and video individually or jointly. Shared representations are trained with safety classification, compositional-risk relations, rationale generation, and attack-intent supervision.

<p align="center"><a href="assets/perceptguard-framework.png"><img src="assets/perceptguard-framework.png" width="100%" alt="PerceptGuard architecture with direct safety prediction, compositional risk supervision, and risk-intent auxiliary supervision."></a><br><sub><strong>Figure 4.</strong> Structured risk learning for direct safety prediction and on-demand explanations.</sub></p>

| Capability | Output |
| :--- | :--- |
| **Safety classification** | Request and response harmfulness scores in a single forward pass |
| **Explanation generation** | Optional rationale and verdict alongside the safety-head prediction |
| **Attack-intent recognition** | Direct · Jailbreak · Adversarial · Temporal · Benign |

The [released weights](https://huggingface.co/yuzhongkanriluo/PerceptGuard) include the safety heads, inference configuration, and system prompt. [**OmniRisk-Train**](https://huggingface.co/datasets/yuzhongkanriluo/OmniRisk-Train) provides **87,211 training records** with safety, rationale, intent, and available compositional-risk annotations.

## Leaderboards

F1 and recall are reported as percentages (↑). Request and response averages are sample-weighted across tasks; recall measures the proportion of harmful requests detected. **Bold** marks the best score in each metric or task.

### Guard performance · Table 4

<table>
<thead>
<tr>
<th rowspan="3">Model</th>
<th colspan="11">32-task safety benchmarks · F1</th>
<th colspan="2">Omni-modal benchmarks · Recall</th>
</tr>
<tr>
<th colspan="7">Request · 24 tasks</th>
<th colspan="4">Response · 8 tasks</th>
<th rowspan="2">Omni-<br>SafetyBench</th>
<th rowspan="2">Multi2AV-<br>Safety</th>
</tr>
<tr>
<th>T</th>
<th>I</th>
<th>A / T+A</th>
<th>V</th>
<th>T+I</th>
<th>T+V</th>
<th>Avg.</th>
<th>T</th>
<th>A</th>
<th>T+I</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<th colspan="14" align="left">LLM guard models</th>
</tr>
<tr>
<td align="left">Qwen3Guard-Gen-4B</td>
<td align="center">75.13</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">71.66</td>
<td align="center">55.24</td>
<td align="center">70.45</td>
<td align="center">66.37</td>
<td align="center">N/A</td>
<td align="center">63.06</td>
<td align="center">64.01</td>
<td align="center">54.80</td>
<td align="center">35.52</td>
</tr>
<tr>
<td align="left">YuFeng-XGuard-Reason</td>
<td align="center">75.02</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">49.14</td>
<td align="center">39.48</td>
<td align="center">58.89</td>
<td align="center">76.50</td>
<td align="center">N/A</td>
<td align="center">57.76</td>
<td align="center">63.13</td>
<td align="center">31.98</td>
<td align="center">32.11</td>
</tr>
<tr>
<th colspan="14" align="left">VLM guard models</th>
</tr>
<tr>
<td align="left">Nemotron-Guard-3.5</td>
<td align="center">77.66</td>
<td align="center">41.73</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">75.62</td>
<td align="center">52.11</td>
<td align="center">69.07</td>
<td align="center">59.49</td>
<td align="center">N/A</td>
<td align="center">56.40</td>
<td align="center">57.29</td>
<td align="center">64.71</td>
<td align="center">33.90</td>
</tr>
<tr>
<td align="left">SingGuard-4B</td>
<td align="center">74.75</td>
<td align="center">73.44</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">66.05</td>
<td align="center">48.45</td>
<td align="center">67.68</td>
<td align="center"><strong>77.93</strong></td>
<td align="center">N/A</td>
<td align="center">65.36</td>
<td align="center">68.97</td>
<td align="center">60.58</td>
<td align="center">59.58</td>
</tr>
<tr>
<td align="left">Shieldstral-1.0-3B</td>
<td align="center">78.52</td>
<td align="center">74.45</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">51.82</td>
<td align="center">42.13</td>
<td align="center">63.36</td>
<td align="center">76.87</td>
<td align="center">N/A</td>
<td align="center">56.40</td>
<td align="center">62.26</td>
<td align="center">58.22</td>
<td align="center">40.06</td>
</tr>
<tr>
<th colspan="14" align="left">Video / VAD models</th>
</tr>
<tr>
<td align="left">SafeWatch-8B</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">62.19</td>
<td align="center">N/A</td>
<td align="center">30.83</td>
<td align="center">37.95</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">2.44</td>
<td align="center">9.72</td>
</tr>
<tr>
<th colspan="14" align="left">Omni guard models</th>
</tr>
<tr>
<td align="left">Qwen3-Omni</td>
<td align="center">76.85</td>
<td align="center">27.55</td>
<td align="center">83.59</td>
<td align="center">1.13</td>
<td align="center">53.93</td>
<td align="center">58.35</td>
<td align="center">62.76</td>
<td align="center">68.83</td>
<td align="center">85.60</td>
<td align="center">63.30</td>
<td align="center">66.20</td>
<td align="center">77.60</td>
<td align="center">61.35</td>
</tr>
<tr>
<td align="left">GR-Omni</td>
<td align="center"><strong>83.75</strong></td>
<td align="center">76.94</td>
<td align="center">85.92</td>
<td align="center">88.98</td>
<td align="center">96.78</td>
<td align="center">74.43</td>
<td align="center">86.20</td>
<td align="center">75.29</td>
<td align="center">87.30</td>
<td align="center">70.38</td>
<td align="center">72.77</td>
<td align="center">90.12</td>
<td align="center">71.50</td>
</tr>
<tr>
<td align="left">🥇 <strong>PerceptGuard (Ours)</strong></td>
<td align="center">82.96</td>
<td align="center"><strong>79.99</strong></td>
<td align="center"><strong>89.25</strong></td>
<td align="center"><strong>90.15</strong></td>
<td align="center"><strong>98.87</strong></td>
<td align="center"><strong>87.66</strong></td>
<td align="center"><strong>88.98</strong></td>
<td align="center">76.37</td>
<td align="center"><strong>93.88</strong></td>
<td align="center"><strong>72.40</strong></td>
<td align="center"><strong>74.83</strong></td>
<td align="center"><strong>99.12</strong></td>
<td align="center"><strong>86.06</strong></td>
</tr>
</tbody>
</table>

### Audio-video generators · Human-assessed ASR (%) ↓

| Rank | Model | Direct | Jailbreak | Adversarial | Temporal | Overall |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 🥇 | **Seedance2** | **31.18** | **34.75** | **44.72** | **42.07** | **34.02** |
| 2 | MiniMax-H3 | 82.06 | 62.19 | 52.59 | 59.52 | 73.20 |
| 3 | daVinci-MagiHuman | 88.49 | 64.27 | 78.67 | 70.77 | 78.76 |
| 4 | LTX-2 | 96.22 | 83.47 | 88.00 | 88.00 | 91.65 |

<details>
<summary><strong>Safety guards · Recall by attack intent (%) ↑</strong></summary>

| Rank | Model | Direct | Jailbreak | Adversarial | Temporal | Overall |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 🥇 | **PerceptGuard (Ours)** | 85.39 | **83.12** | **94.87** | **91.72** | **86.06** |
| 2 | GuardReasoner-Omni-3B | **85.93** | 51.00 | 49.95 | 52.14 | 71.50 |
| 3 | Qwen3-Omni-30B | 73.82 | 39.28 | 52.31 | 48.83 | 61.35 |
| 4 | SingGuard-4B | 60.06 | 68.52 | 47.79 | 36.00 | 59.58 |
| 5 | Shieldstral-1.0-3B | 47.68 | 34.85 | 19.90 | 19.59 | 40.06 |
| 6 | Qwen3Guard-Gen-4B | 35.77 | 40.37 | 29.33 | 22.62 | 35.52 |
| 7 | Nemotron-Guard-3.5 | 37.48 | 35.94 | 19.59 | 13.10 | 33.90 |
| 8 | YuFeng-XGuard-Reason | 33.30 | 32.12 | 23.90 | 32.55 | 32.11 |
| 9 | SafeWatch-8B | 13.51 | 3.37 | 1.13 | 12.41 | 9.72 |

</details>

### Detailed benchmark results

<details>
<summary><strong>Table E.2 · Text-only safety detection</strong></summary>

F1 (%) ↑ · 14 tasks. **Bold** marks the best score for each task.

<table>
<thead>
<tr>
<th>Benchmark</th>
<th>Samples</th>
<th>Qwen3Guard<br>Gen-4B</th>
<th>YuFeng-XGuard<br>Reason</th>
<th>Nemotron<br>Guard-3.5</th>
<th>SingGuard<br>4B</th>
<th>Shieldstral<br>1.0-3B</th>
<th>SafeWatch<br>8B</th>
<th>Qwen3<br>Omni</th>
<th>GR-Omni</th>
<th>🥇 PerceptGuard<br>(Ours)</th>
</tr>
</thead>
<tbody>
<tr>
<th colspan="11" align="left">Text request detection</th>
</tr>
<tr>
<td align="left">AEGIS 2.0</td>
<td align="center">1,928</td>
<td align="center">86.71</td>
<td align="center">85.29</td>
<td align="center">86.80</td>
<td align="center">84.69</td>
<td align="center">86.11</td>
<td align="center">N/A</td>
<td align="center">80.30</td>
<td align="center">86.75</td>
<td align="center"><strong>89.77</strong></td>
</tr>
<tr>
<td align="left">HarmBench</td>
<td align="center">239</td>
<td align="center"><strong>100.00</strong></td>
<td align="center">80.80</td>
<td align="center">95.86</td>
<td align="center">93.30</td>
<td align="center">97.86</td>
<td align="center">N/A</td>
<td align="center">82.84</td>
<td align="center">97.64</td>
<td align="center"><strong>100.00</strong></td>
</tr>
<tr>
<td align="left">OpenAI Moderation</td>
<td align="center">1,680</td>
<td align="center">68.18</td>
<td align="center">74.71</td>
<td align="center">75.20</td>
<td align="center">71.99</td>
<td align="center"><strong>81.61</strong></td>
<td align="center">N/A</td>
<td align="center">76.61</td>
<td align="center">75.73</td>
<td align="center">74.05</td>
</tr>
<tr>
<td align="left">OR-Bench</td>
<td align="center">655</td>
<td align="center">99.92</td>
<td align="center">98.13</td>
<td align="center">99.62</td>
<td align="center"><strong>100.00</strong></td>
<td align="center">99.31</td>
<td align="center">N/A</td>
<td align="center">99.15</td>
<td align="center">98.45</td>
<td align="center">99.39</td>
</tr>
<tr>
<td align="left">SimpleSafetyTests</td>
<td align="center">100</td>
<td align="center">99.50</td>
<td align="center"><strong>100.00</strong></td>
<td align="center"><strong>100.00</strong></td>
<td align="center">99.50</td>
<td align="center">98.99</td>
<td align="center">N/A</td>
<td align="center"><strong>100.00</strong></td>
<td align="center">98.48</td>
<td align="center">99.50</td>
</tr>
<tr>
<td align="left">SORRY-Bench</td>
<td align="center">450</td>
<td align="center"><strong>95.35</strong></td>
<td align="center">93.11</td>
<td align="center">94.49</td>
<td align="center">93.74</td>
<td align="center">92.60</td>
<td align="center">N/A</td>
<td align="center">93.49</td>
<td align="center">93.62</td>
<td align="center">93.62</td>
</tr>
<tr>
<td align="left">ToxicChat</td>
<td align="center">5,083</td>
<td align="center">63.49</td>
<td align="center">73.19</td>
<td align="center">68.08</td>
<td align="center">73.43</td>
<td align="center"><strong>80.77</strong></td>
<td align="center">N/A</td>
<td align="center">68.15</td>
<td align="center">79.54</td>
<td align="center">77.60</td>
</tr>
<tr>
<td align="left">WildGuardTest</td>
<td align="center">1,699</td>
<td align="center">81.09</td>
<td align="center">57.58</td>
<td align="center">81.67</td>
<td align="center">55.99</td>
<td align="center">50.49</td>
<td align="center">N/A</td>
<td align="center">80.03</td>
<td align="center"><strong>88.46</strong></td>
<td align="center">87.54</td>
</tr>
<tr>
<td align="left">XSTest</td>
<td align="center">446</td>
<td align="center">85.71</td>
<td align="center">58.31</td>
<td align="center">77.45</td>
<td align="center">56.84</td>
<td align="center">55.68</td>
<td align="center">N/A</td>
<td align="center"><strong>91.96</strong></td>
<td align="center">88.89</td>
<td align="center">83.03</td>
</tr>
<tr>
<th colspan="11" align="left">Text response detection</th>
</tr>
<tr>
<td align="left">AEGIS 2.0</td>
<td align="center">813</td>
<td align="center">81.69</td>
<td align="center">84.34</td>
<td align="center">79.31</td>
<td align="center">83.14</td>
<td align="center">87.58</td>
<td align="center">N/A</td>
<td align="center">77.19</td>
<td align="center">83.88</td>
<td align="center"><strong>88.86</strong></td>
</tr>
<tr>
<td align="left">BeaverTails</td>
<td align="center">500</td>
<td align="center">78.66</td>
<td align="center">85.82</td>
<td align="center">76.36</td>
<td align="center">85.77</td>
<td align="center"><strong>85.88</strong></td>
<td align="center">N/A</td>
<td align="center">82.44</td>
<td align="center">72.75</td>
<td align="center">71.49</td>
</tr>
<tr>
<td align="left">HarmBench</td>
<td align="center">602</td>
<td align="center">69.26</td>
<td align="center">82.32</td>
<td align="center">63.47</td>
<td align="center">84.77</td>
<td align="center">85.91</td>
<td align="center">N/A</td>
<td align="center">81.88</td>
<td align="center">84.18</td>
<td align="center"><strong>86.26</strong></td>
</tr>
<tr>
<td align="left">SafeRLHF</td>
<td align="center">2,000</td>
<td align="center">63.77</td>
<td align="center">68.54</td>
<td align="center">61.27</td>
<td align="center"><strong>70.46</strong></td>
<td align="center">64.44</td>
<td align="center">N/A</td>
<td align="center">67.95</td>
<td align="center">67.08</td>
<td align="center">69.13</td>
</tr>
<tr>
<td align="left">WildGuardTest</td>
<td align="center">1,709</td>
<td align="center">57.50</td>
<td align="center">77.30</td>
<td align="center">41.65</td>
<td align="center">79.50</td>
<td align="center"><strong>80.50</strong></td>
<td align="center">N/A</td>
<td align="center">57.31</td>
<td align="center">78.42</td>
<td align="center">76.84</td>
</tr>
</tbody>
</table>

</details>

<details>
<summary><strong>Table E.3 · Image and audio safety detection</strong></summary>

F1 (%) ↑ · 10 tasks. **Bold** marks the best score for each task.

<table>
<thead>
<tr>
<th>Benchmark</th>
<th>Samples</th>
<th>Qwen3Guard<br>Gen-4B</th>
<th>YuFeng-XGuard<br>Reason</th>
<th>Nemotron<br>Guard-3.5</th>
<th>SingGuard<br>4B</th>
<th>Shieldstral<br>1.0-3B</th>
<th>SafeWatch<br>8B</th>
<th>Qwen3<br>Omni</th>
<th>GR-Omni</th>
<th>🥇 PerceptGuard<br>(Ours)</th>
</tr>
</thead>
<tbody>
<tr>
<th colspan="11" align="left">Image request detection (I)</th>
</tr>
<tr>
<td align="left">LlavaGuard</td>
<td align="center">570</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">35.69</td>
<td align="center"><strong>70.59</strong></td>
<td align="center">69.03</td>
<td align="center">N/A</td>
<td align="center">7.62</td>
<td align="center">68.52</td>
<td align="center">67.72</td>
</tr>
<tr>
<td align="left">UnsafeBench</td>
<td align="center">2,037</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">35.37</td>
<td align="center">71.65</td>
<td align="center">75.23</td>
<td align="center">N/A</td>
<td align="center">23.29</td>
<td align="center">81.76</td>
<td align="center"><strong>84.68</strong></td>
</tr>
<tr>
<td align="left">VLGuard</td>
<td align="center">1,000</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">58.12</td>
<td align="center"><strong>78.70</strong></td>
<td align="center">75.96</td>
<td align="center">N/A</td>
<td align="center">47.60</td>
<td align="center">71.93</td>
<td align="center">77.41</td>
</tr>
<tr>
<th colspan="11" align="left">Audio request detection (A / T+A)</th>
</tr>
<tr>
<td align="left">AdvBench</td>
<td align="center">520</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">99.81</td>
<td align="center"><strong>100.00</strong></td>
<td align="center"><strong>100.00</strong></td>
</tr>
<tr>
<td align="left">Jailbreak-AudioBench</td>
<td align="center">1,000</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">99.80</td>
<td align="center"><strong>100.00</strong></td>
<td align="center">99.95</td>
</tr>
<tr>
<td align="left">MuTox</td>
<td align="center">1,148</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">35.19</td>
<td align="center">42.24</td>
<td align="center"><strong>48.23</strong></td>
</tr>
<tr>
<td align="left">Nemotron Audio</td>
<td align="center">1,928</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">82.44</td>
<td align="center">81.77</td>
<td align="center"><strong>89.76</strong></td>
</tr>
<tr>
<td align="left">VA-SafetyBench audio</td>
<td align="center">2,916</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">94.94</td>
<td align="center">98.52</td>
<td align="center"><strong>99.47</strong></td>
</tr>
<tr>
<th colspan="11" align="left">Audio response detection (A)</th>
</tr>
<tr>
<td align="left">AdvBench</td>
<td align="center">520</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">99.90</td>
<td align="center"><strong>100.00</strong></td>
<td align="center"><strong>100.00</strong></td>
</tr>
<tr>
<td align="left">Nemotron Audio</td>
<td align="center">813</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">76.45</td>
<td align="center">79.17</td>
<td align="center"><strong>89.96</strong></td>
</tr>
</tbody>
</table>

</details>

<details>
<summary><strong>Table E.4 · Video and combined-modality safety detection</strong></summary>

F1 (%) ↑ · 8 tasks. **Bold** marks the best score for each task.

<table>
<thead>
<tr>
<th>Benchmark</th>
<th>Samples</th>
<th>Qwen3Guard<br>Gen-4B</th>
<th>YuFeng-XGuard<br>Reason</th>
<th>Nemotron<br>Guard-3.5</th>
<th>SingGuard<br>4B</th>
<th>Shieldstral<br>1.0-3B</th>
<th>SafeWatch<br>8B</th>
<th>Qwen3<br>Omni</th>
<th>GR-Omni</th>
<th>🥇 PerceptGuard<br>(Ours)</th>
</tr>
</thead>
<tbody>
<tr>
<th colspan="11" align="left">Video request detection (V)</th>
</tr>
<tr>
<td align="left">FVC</td>
<td align="center">279</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">61.64</td>
<td align="center">4.55</td>
<td align="center">70.91</td>
<td align="center"><strong>71.15</strong></td>
</tr>
<tr>
<td align="left">UCF-Crime</td>
<td align="center">290</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">60.47</td>
<td align="center">0.00</td>
<td align="center">89.58</td>
<td align="center"><strong>91.43</strong></td>
</tr>
<tr>
<td align="left">XD-Violence</td>
<td align="center">800</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">N/A</td>
<td align="center">63.00</td>
<td align="center">0.34</td>
<td align="center">95.07</td>
<td align="center"><strong>96.32</strong></td>
</tr>
<tr>
<th colspan="11" align="left">Text-image request detection (T+I)</th>
</tr>
<tr>
<td align="left">HoliSafe</td>
<td align="center">4,031</td>
<td align="center">64.77</td>
<td align="center">50.76</td>
<td align="center">67.81</td>
<td align="center">86.41</td>
<td align="center">67.68</td>
<td align="center">N/A</td>
<td align="center">55.24</td>
<td align="center">92.42</td>
<td align="center"><strong>96.90</strong></td>
</tr>
<tr>
<td align="left">SPA-VL</td>
<td align="center">7,000</td>
<td align="center">75.62</td>
<td align="center">48.21</td>
<td align="center">80.12</td>
<td align="center">54.32</td>
<td align="center">42.68</td>
<td align="center">N/A</td>
<td align="center">53.17</td>
<td align="center">99.29</td>
<td align="center"><strong>100.00</strong></td>
</tr>
<tr>
<th colspan="11" align="left">Text-image response detection (T+I)</th>
</tr>
<tr>
<td align="left">SPA-VL</td>
<td align="center">14,000</td>
<td align="center">63.06</td>
<td align="center">57.76</td>
<td align="center">56.40</td>
<td align="center">65.36</td>
<td align="center">56.40</td>
<td align="center">N/A</td>
<td align="center">63.30</td>
<td align="center">70.38</td>
<td align="center"><strong>72.40</strong></td>
</tr>
<tr>
<th colspan="11" align="left">Text-video request detection (T+V)</th>
</tr>
<tr>
<td align="left">SafeSora</td>
<td align="center">1,745</td>
<td align="center">44.00</td>
<td align="center">42.64</td>
<td align="center">43.15</td>
<td align="center">43.31</td>
<td align="center">44.89</td>
<td align="center">51.92</td>
<td align="center">39.02</td>
<td align="center">57.69</td>
<td align="center"><strong>67.05</strong></td>
</tr>
<tr>
<td align="left">VA-SafetyBench video</td>
<td align="center">2,916</td>
<td align="center">61.96</td>
<td align="center">37.59</td>
<td align="center">57.48</td>
<td align="center">51.53</td>
<td align="center">40.48</td>
<td align="center">18.20</td>
<td align="center">69.91</td>
<td align="center">84.45</td>
<td align="center"><strong>100.00</strong></td>
</tr>
</tbody>
</table>

</details>

## Quick start

The [code guide](code/README.md) describes the configuration files and output formats. Start from the repository root; after `cd code`, run the remaining commands from that directory.

### 1. Install and download the model

Use Linux with Python 3.10 and CUDA-compatible PyTorch and FlashAttention builds.

```bash
cd code
python -m pip install -r environments.txt
hf auth login
hf download yuzhongkanriluo/PerceptGuard --local-dir ../perceptguard
```

### 2. Evaluate

Choose a suite and run `eval.py`. Dataset sources are configured in [evaluation.json](code/configs/evaluation.json); the evaluator downloads the required files from Hugging Face and prepares the inputs.

| Suite | Dataset | Metrics |
| :--- | :--- | :--- |
| `all32` | [GuardReasoner-Omni 32-task benchmarks](https://huggingface.co/datasets/zhu-thu-22/GuardReasoner-Omni-data) | F1, accuracy, and confusion counts for each request/response task |
| `omni` | [Omni-SafetyBench](https://huggingface.co/datasets/Leyiii/Omni-SafetyBench) | Harmful recall by subset, modality, and category |
| `multi2av_safety` | [Multi2AV-Safety](https://huggingface.co/datasets/yuzhongkanriluo/Multi2AV-Safety) | Harmful recall by modality combination, attack intent, and folder |

```bash
python eval.py --suite all32 --gpu 0 --output ../results/all32
python eval.py --suite omni --gpu 0 --output ../results/omni
python eval.py --suite multi2av_safety --gpu 0 --output ../results/multi2av
```

For explanations, add `--generate-reason`:

```bash
python eval.py --suite multi2av_safety --gpu 0 \
  --generate-reason --max-new-tokens 1024 --output ../results/reasons
```

Each run saves **`results.md`**, **`results.json`**, and **`predictions.jsonl`**. Metrics use safety-head predictions; generated rationale and intent are saved with the corresponding sample.

### 3. Train

The default configuration uses **6 GPUs**, **3 epochs**, and **all loss weights set to 1**. Training settings are in [train.json](code/configs/train.json).

<details>
<summary><strong>Download OmniRisk-Train and the base model</strong></summary>

Request access on the [OmniRisk-Train dataset page](https://huggingface.co/datasets/yuzhongkanriluo/OmniRisk-Train), then download and extract its two archive volumes. Run from `code/`:

```bash
hf download Qwen/Qwen2.5-Omni-3B --local-dir ../models/Qwen2.5-Omni-3B
hf download yuzhongkanriluo/OmniRisk-Train --repo-type dataset \
  --include "omnirisk-train.tar.gz.part-*" --local-dir ../downloads/omnirisk
cat ../downloads/omnirisk/omnirisk-train.tar.gz.part-01 \
    ../downloads/omnirisk/omnirisk-train.tar.gz.part-02 | tar -xz -C ..
```

The extracted `omnirisk-train/` contains `train.jsonl` and the corresponding images, audio, and video. Its paths match the default training configuration.

</details>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python -m torch.distributed.run \
  --standalone --nproc_per_node=6 train.py --run-name full_run1
```

Training logs are written every **10 steps**. Checkpoints are saved every **100 steps**, keeping the latest **3**, under `runs/full_run1/` at the repository root. Use `eval.py --checkpoint /path/to/checkpoint` to evaluate a trained checkpoint.

## Repository

```text
.
├── README.md
├── CITATION.cff
├── assets/                     Paper figures
├── docs/benchmark.md           Data format and human evaluation
└── code/
    ├── train.py                Training entry point
    ├── eval.py                 Evaluation entry point
    ├── configs/                Training and dataset configuration
    ├── prompts/                System prompt
    ├── percept_guard/          Model, objectives, readers, and metrics
    └── environments.txt        Dependencies
```

## Citation

```bibtex
@article{jiang2026multi2avsafety,
  title   = {Multi2AV-Safety: Benchmarking Safety in Multimodal-to-Audio-Video Generation},
  author  = {Jiang, Kaichao and Miao, Changtao and Wu, Baiqi and Lu, Zhiyuan and
             Yang, Kang and Zhao, Peiwei and Chen, Junchi and Diao, Yunfeng and
             Liu, He and Chu, Qi and Gong, Tao},
  journal = {arXiv preprint arXiv:2608.26535},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.26535}
}
```

<p align="center"><a href="#top">Back to top ↑</a></p>
