# Loop Surgery — retrofitting recurrence into Qwen3.5 (Phase 1: 0.8B)

คำถาม: การวนชั้นกลางซ้ำ (looped transformer) โดยไม่เพิ่มพารามิเตอร์ ช่วยให้โมเดล cyber "ให้เหตุผลลึกขึ้น" จริงไหม
เทียบกับ **unlooped twin** (LoRA ชุดเดียวกัน data เดียวกัน ลำดับเดียวกัน จำนวน step เท่ากัน แต่ไม่วน)

## วิธี (`loopify.py`)

```
e = input ของชั้น start (ผลของ prelude)
h = span(e)                                  pass 1 = โมเดลเดิม
for k in 2..K:
    x = (h + e) / 2                          input injection ทุกรอบ
    h = h + gate[k-2] ⊙ (span_k(x) − x)      gate เริ่ม 0 → เท่ากับ base แบบ bit-exact
```

- base แช่แข็ง; เทรนแค่ LoRA r16 (ทุก linear ใน decoder) + gate `(K−1, hidden)` (0.8B: 1,024 ต่อรอบ)
- น้ำหนักของ span ใช้ร่วมกันทุกรอบ (+LoRA ตัวเดียวกัน) ร่วมกับ input injection ไม่ได้วนซ้ำเฉยๆ
- แต่ละรอบที่วนใช้ cache slot ของตัวเอง (`layer_idx = N + (k−1)·S + j`): Gated DeltaNet มี conv/recurrent state ของตัวเอง
  และชั้น full attention มี KV ของตัวเอง; ต่อ slot อัตโนมัติใน `DynamicCache`
- ใช้ forward hooks แทนการแก้ module tree → state_dict/ชื่อ adapter ของ PEFT ไม่เปลี่ยน; ปรับ `loop.n_passes` ตอน inference ได้
  (วัด loop=1 บนโมเดลที่เทรนแบบ loop เพื่อแยกผลของ "ความลึก" ออกจากผลของ "การเทรน")
- ต้องใช้ transformers ที่ checkpoint `forward` (hook อยู่นอก checkpoint) — ทดสอบกับ 5.24.0
- ไม่ใช้ unsloth: unsloth patch forward ของ decoder ชนกับ hook/loop; ใช้ PEFT ตรงๆ

การตรวจที่ assert ไว้:
| check | ที่ไหน |
|---|---|
| gate=0 → logits เท่า base ทุกบิต, n_passes=1 → เท่า base | `python loopify.py` (CPU, โมเดลจิ๋ว) + `train.py` ก่อนเทรน (loop+LoRA init เทียบ base) |
| cached decoding = full recomputation (K=1,2,3) | `loopify.py` และ `eval.py --check` (fp32, โมเดลจริงหลังเทรน) |
| test จับ state ปนกันได้จริง | mutation: บังคับให้ทุก pass ใช้ slot เดียวกัน → assert fail |
| gate ได้ gradient ที่ค่า 0 (gradient checkpointing เปิด) | `loopify.py` |
| loss spike (loss > 2×EMA **และ** > EMA+0.5) → ลด LR ของ gate ครึ่งหนึ่งอัตโนมัติ (log `SPIKE`) | `train.py` |

## ข้อมูล (`tasks.py`)

Eval (งานเชิงวิเคราะห์/ป้องกันเท่านั้น):
- **eval140** — โจทย์หลายขั้นสังเคราะห์ เฉลยตายตัว 4 หมวด × ความยาก d1–5 × 7 ข้อ
  - `code_review`: ตาม taint จาก `request.*` ผ่าน d hop (ปนกับ chain หลอก, sanitizer ผิดประเภท) → ตอบ CWE หรือ NONE
  - `log_triage`: SSH log หลาย IP + กฎในโจทย์ → `CRITICAL=…; HIGH=…`
  - `vuln_impact`: advisory หลายช่วงเวอร์ชัน + inventory (มีค่าขอบ, แพ็กเกจชื่อคล้าย) → host→fix version
  - `incident_timeline`: evidence หลาย timezone → เรียงเหตุการณ์ (ตั้งแต่ d2 การอ่านเวลาแบบไม่แปลง tz ให้ลำดับผิดเสมอ;
    คำอธิบายเหตุการณ์สุ่ม จึงเดาจาก kill chain ไม่ได้)
  - วัด exact match + partial credit (rubric: ราย field / F1 / pairwise order)
- **eval_ext600** — generator เดียวกัน seed ต่างกัน 600 ข้อ ไว้เพิ่ม power ของการทดสอบนัยสำคัญ
- **CyberMetric-500, CTIBench MCQ-250, CTIBench CVE→CWE-100** — ข้อเดียวกับ `../cyber_bench/cyber_bench.py`
  (ตรวจแล้วตรงทุกข้อ). MCQ วัดด้วย log-likelihood ของตัวเลือก (base model ไม่มีปัญหา format), CVE→CWE ใช้ greedy generation

Train (22,440 แถว, เหมือนกันทุก variant): synthetic d1–4 9,600 (d5 ไม่มีใน train) + CyberMetric-10000 ที่ตัดคำถามซ้ำกับ
CyberMetric-500 ออก (เดิมซ้ำ 487/500) 9,691 + CTIBench แถวนอก subset ที่ใช้ eval 3,149.
⇒ ตัวเลข benchmark ใช้เทียบ variant กันเองเท่านั้น ไม่ใช่เทียบกับ leaderboard

## รัน (Phase 1)

```bash
bash run.sh          # บน pod: install → download → build data → selftests → train a/b/c → cache check → eval → report
```
- (a) `--K 1` unlooped twin, (b) `--K 2`, (c) `--K 3`; span `[8,16)` = 8 ชั้นกลาง (6 linear + 2 full attention)
- 1 epoch = 1,402 steps, micro-batch 8 × accum 2, max_len 2048, LR LoRA 2e-4 / gate 1e-3, cosine, seed 0, bf16, grad checkpointing
- eval: base, (a), (b) ที่ loop=1,2, (c) ที่ loop=1,2,3 + ms/token (batch 1, 8 prompts × 64 tokens)
- นัยสำคัญ: exact McNemar แบบจับคู่ข้อต่อข้อ เทียบกับ twin; เกณฑ์ไปต่อ = (b) หรือ (c) ชนะ (a) ที่ p<0.05 บน eval140/eval_ext600

## ผล (Phase 1, 0.8B — รัน 2026-12-08 บน A100 SXM 80GB, ~4.3 ชม., ~$6)

### ความถูกต้อง + ความเร็ว
| model (loop ตอน inference) | eval140 | eval140 d5 | eval_ext600 | CyberMetric-500 | CTI-MCQ-250 | CVE2CWE-100 | ms/token | prefill ms |
|---|---|---|---|---|---|---|---|---|
| base | 5.7 (18.7) | 7.1 | 4.0 (17.2) | 73.0 (73.4) | 36.4 (36.5) | 0.0* | 29.2 | 44.8 |
| **(a) twin** K=1 | **69.3** (81.8) | 64.3 | 67.5 (81.3) | 79.6 (79.3) | 72.4 (72.3) | **60.0** (58.1) | 52.4 | 69.2 |
| (b) K=2 @1 | 65.7 (80.4) | 64.3 | 69.5 (84.3) | 79.4 (79.1) | **74.4** (74.3) | 57.0 (52.7) | 53.1 | 69.9 |
| (b) K=2 @2 | 65.7 (80.4) | 64.3 | 69.3 (84.2) | 79.4 (79.1) | 73.2 (73.1) | 57.0 (52.7) | 71.0 | 93.1 |
| (c) K=3 @1 | 67.1 (81.2) | 64.3 | **70.7** (84.2) | 80.0 (79.7) | 72.8 (72.7) | 57.0 (55.4) | 53.0 | 69.8 |
| (c) K=3 @2 | 67.9 (81.9) | 64.3 | 70.3 (84.0) | **80.4** (80.1) | 72.4 (72.3) | 57.0 (55.4) | 70.6 | 92.2 |
| (c) K=3 @3 | 67.9 (82.1) | 64.3 | 70.5 (84.2) | **80.4** (80.1) | 72.4 (72.3) | 57.0 (55.4) | 88.2 | 115.3 |

synthetic: exact match % (partial credit %). benchmark: accuracy % (accuracy บน clean subset = ข้อที่ไม่มี near-duplicate
ใน train, 815/850 ข้อ — ดู `overlap.py`). \*base ได้ 0 ที่ CVE2CWE เพราะ harness (หยุดที่ newline/16 token ก่อน base จะพิมพ์บรรทัด CWE)
ไม่ใช่เพราะไม่รู้. ms/token: batch 1, LoRA ยังไม่ merge, ถูกจำกัดด้วย CPU launch (GPU ~27%) — ใช้เทียบสัมพัทธ์เท่านั้น

### McNemar แบบจับคู่ เทียบ twin (ข้อที่ loop ถูกคนเดียว / twin ถูกคนเดียว, p)
| | eval140 | eval_ext600 | synthetic รวม 740 | CM-500 | CTI-MCQ | CVE2CWE |
|---|---|---|---|---|---|---|
| (b) @1 | 5/10 p=0.30 | 33/21 p=0.13 | 38/31 p=0.47 | 19/20 p=1 | 11/6 p=0.33 | 3/6 p=0.51 |
| (b) @2 | 5/10 p=0.30 | 33/22 p=0.18 | 38/32 p=0.55 | 19/20 p=1 | 10/8 p=0.82 | 3/6 p=0.51 |
| (c) @1 | 4/7 p=0.55 | **34/15 p=0.009** | 38/22 p=0.052 | 15/13 p=0.85 | 8/7 p=1 | 1/4 p=0.38 |
| (c) @2 | 5/7 p=0.77 | **32/15 p=0.019** | 37/22 p=0.067 | 17/13 p=0.59 | 6/6 p=1 | 1/4 p=0.38 |
| (c) @3 | 5/7 p=0.77 | **32/14 p=0.011** | 37/21 p=0.048 | 17/13 p=0.59 | 6/6 p=1 | 1/4 p=0.38 |

ราย category (synthetic 740 ข้อ): code_review twin 55.1 → (b) 58.4 → (c)@1 61.1 / @3 61.6; incident_timeline 19.5 → 21.1 → 21.1 / 20.5;
log_triage (~96%) กับ vuln_impact (~100%) อิ่มตัวแล้ว แยกอะไรไม่ได้.

### เทรน
| run | นาที | eval_loss สุดท้าย | \|gate\| เฉลี่ย (max) | SPIKE |
|---|---|---|---|---|
| (a) K=1 | 31.7 | 0.0770 | – | (36 ครั้งที่เป็นแค่ noise, ไม่มีผลเพราะไม่มี gate) |
| (b) K=2 | 39.3 | 0.0722 | 0.017 (0.064) | 0 |
| (c) K=3 | 48.3 | 0.0723 | 0.017 / 0.017 (0.068), สอง gate corr 0.9998 | 0 |

- identity check บนโมเดลจริง: |loop+LoRA(init) − base| = 0 ทุก run; cache check fp32 ผ่านทุก pass (token ตรง, max|Δlogit| 2–3e-2
  ซึ่งเป็น floor ของ fla chunk-vs-recurrent kernel ที่ pass=1 อยู่แล้ว — loop ไม่เพิ่ม error)
- spike guard เดิม (loss > 2×EMA) ติด 29 ครั้งใน run (a) จาก noise ของ batch ผสม → เพิ่มเงื่อนไข > EMA+0.5 ก่อนเริ่ม (b); (a) ไม่ได้รับผล
- gate สองตัวของ K=3 เท่ากันเกือบทุกบิต: ตอน gate=0 pass 2 และ 3 ได้ input/output เดียวกัน → gradient เท่ากัน → ขณะ gate เล็ก
  K=3 ≈ K=2 ที่ gate ×2

### สรุป: **ไม่ผ่าน go** — loop ไม่คุ้มที่ scale นี้ ไม่ขึ้น Phase 2 (9B) ด้วย recipe นี้

1. **ความลึกที่เพิ่มไม่ได้ถูกใช้.** โมเดลที่เทรนแบบ loop ให้ผลเท่ากันไม่ว่าจะวนกี่รอบตอน inference: (b)@1 vs @2 ทำนายต่างกัน 27/1,590 ข้อ,
   (c)@1 vs @3 ต่างกัน 46/1,590 ข้อ; accuracy @1 ≈ @2 ≈ @3 ทุกชุด. gate เปิดแค่ ~1.7% (max 7%) — pass เพิ่มแทบไม่เปลี่ยน h
2. **ผลบวกเดียวที่มีนัยสำคัญ ((c) บน eval_ext600, p≈0.01) ไม่ได้มาจาก loop.** มันอยู่ที่ (c)@1 (ปิด loop) ด้วยและแรงที่สุดตรงนั้น
   ⇒ เป็นผลของ "เส้นทางการเทรน" ของ LoRA (forward ที่มี gate ทำให้ gradient ต่างไป ≈ seed อื่น) ไม่ใช่ความลึก.
   และไม่รอด multiple comparison (10 test หลักบน eval140/eval_ext600, Bonferroni 0.005), eval140 ไปทางเดียวกันแต่ไม่มีนัย (4/7),
   และมี seed เดียวต่อ variant — McNemar วัด noise ระดับข้อ ไม่ได้วัดความแปรปรวนระหว่าง run
3. **ต้นทุนจริง:** ms/token +34% (K=2) / +68% (K=3), prefill +33% / +67%, เวลาเทรน +24% / +52% — โดยไม่ได้ accuracy เพิ่มเทียบกับ @1
4. benchmark ไม่ขยับ (CM-500 ±0.8, CTI-MCQ ±2, CVE2CWE −3) ทั้งชุดเต็มและ clean subset

ถ้าจะลองต่อ (ยังไม่ได้ทำ): (i) seed ซ้ำของ (a) และ (c)@1 เพื่อดูว่าผล "เทรนแบบ loop แต่ใช้แบบไม่ loop" เกินความแปรปรวนระหว่าง seed ไหม
(~$1/seed); (ii) ให้ gate มีโอกาสเปิด (gate LR 1e-2, ไม่ decay gate) — ตอนนี้ยังสรุปไม่ได้ว่า "loop ไม่มีประโยชน์" หรือ "recipe ไม่ให้ loop ทำงาน";
(iii) ถ้าจะใช้ benchmark เป็น transfer test แท้ ให้เทรน synthetic อย่างเดียว

ไฟล์: `results/` (ราย item + summary + `README_table.md`), `runs/*/` (adapter, gate, train_log, run.json)

## ทดลองเพิ่ม: bridge แบบ Looped-Qwen4 (2026-12-09, A30 ใน LAN, ฟรี)

ทำตามแบบ "gated_workspace" ของ Looped-Qwen4-35B-A3B (jasontitus/loopedqwen, MIT): **ไม่มี LoRA**, base แช่แข็ง, วนชั้น 8–15,
ทางกลับเข้า loop แบบเรียนได้ (`Entry`: low-rank + rms-match กับ anchor) + `Mixer` ก่อนชั้น full-attention 11/15, rank 64,
gate แยกตาม (รอบที่, รอบที่เหลือ) เริ่มที่ 0 → ตอนเริ่มเท่ากับ base ทุกความลึก (self-test ใน `loopify.py`). 506k params.
twin = โมดูลชุดเดียวกันทำงานในรอบเดียว (ไม่วน). เทรน 1 epoch GSM8K train (7,469 ข้อ, context 4-shot เดียวกับตอน eval),
bridge สุ่ม T∈{2,3} (P(T=2)=0.35); bridge 23 นาที, twin 16 นาที. `run_bridge.sh`, ผลใน `results_bridge/`.

| | NLL held-out (gsm8k_dev200) | GSM8K-250 (4-shot, greedy) | ms/token |
|---|---|---|---|
| base (bridge @T=1) | 0.747 | 44.0 (110) | 32.7 |
| bridge @T=2 | 0.636 | 44.0 (110) | 41.9 |
| bridge @T=3 | 0.635 | 42.0 (105) | 59.1 |
| twin (ไม่วน) | 0.636 | 42.0 (105) | 37.2 |

McNemar แบบจับคู่ (ถูกคนเดียว/ถูกคนเดียว): T2 vs base 27/27 p=1.0; T3 vs base 24/29 p=0.58; twin vs base 26/31 p=0.60;
T2 vs twin 20/15 p=0.50; T3 vs twin 16/16 p=1.0; T3 vs T2 8/13 p=0.38 — ไม่มีคู่ไหนมีนัย (Holm ทุกคู่ = 1.0).

**สรุป:** NLL ลด 15% แต่ **twin ที่ไม่วนก็ลดเท่ากัน** ⇒ มาจาก adapter เรียนสไตล์เฉลย GSM8K ไม่ใช่ความลึก; และ NLL ที่ดีขึ้นไม่แปลงเป็น
accuracy (ทุกแบบ 42–44%). gate เปิด ~5–10%, วน 3 รอบช้าขึ้น 81% ต่อ token. ตรงกับที่ card ของ Looped-Qwen4 รายงานเองว่าความแม่นยำ
ไม่ดีขึ้น (ประโยชน์ที่เขาอ้างคือใช้ think token น้อยลง ซึ่ง base 0.8B ที่ไม่มีโหมดคิดวัดไม่ได้).

## ทดลองเพิ่ม: pointer chasing (ตั้งเกณฑ์ก่อนรัน 2026-12-09, A30 ใน LAN, ฟรี)

ที่มา: บทความของ Kobkrit (kobkrit.com EP.7–8, repo kobkrit/tiny-loop-transformer) พบว่า loop ช่วยงานคิดหลายขั้น แต่ไม่ช่วยงานจำ
ส่วน benchmark ของเรา (CyberMetric/CTI) วัดความรู้ ผลลบที่ได้มาจึงอาจเป็นเพราะโจทย์ส่วนหนึ่ง การทดลองนี้ใช้โจทย์ที่ loop ควรช่วยได้ที่สุด
ถ้ายังไม่ผ่าน ข้อสรุป NO-GO ของ 0.8B ก็ชัดขึ้น

**โจทย์** (`tasks.py hop`): กล่อง A–P 16 ใบเรียงเป็นวงสุ่มวงเดียว ลูกศรเรียงสลับลำดับ ให้เริ่มจากกล่องหนึ่งแล้วเดิน k ก้าว ตอบเป็นตัวอักษรเดียว
แผนที่สุ่มใหม่ทุกข้อ (จำไม่ได้) และ k < 16 จึงไม่วนกลับมาซ้ำ (ทุกก้าวต้องเดินจริง) โอกาสเดาถูก 1/15
train 32,000 ข้อ (k 1–8 เท่ากัน), dev 200 ข้อ (eval_loss ระหว่างเทรน), eval 1,800 ข้อ (k 1–8 ละ 200 + k 9–12 ละ 50)

**แขนการทดลอง** (`run_hop.sh`): recipe ของ Phase 1 ไม่เปลี่ยน (LoRA r16 + gate เริ่ม 0, วนชั้น 8–15, gate LR 1e-3, 1 epoch = 2,000 step)
loop K=3 เทียบ twin K=1 ใช้ data และลำดับเดียวกัน ทำ 3 seed (0, 1, 2) ทุก run อยู่บน A30 ตัวเดียวกัน (ต่างการ์ดได้ผลต่างกัน: Kobkrit EP.8)
eval loop ที่ 1/2/3 รอบ บนน้ำหนักชุดเดียวกัน

**เกณฑ์ GO** (ต้องผ่านทั้งหมด, วัดที่ k 5–8 ซึ่งมี 800 ข้อต่อโมเดล, คำนวณโดย `hop_report.py`):
1. loop@3 − twin ≥ +5 จุด (เฉลี่ย 3 seed)
2. loop@3 ชนะ twin ทุก seed และ McNemar แบบจับคู่ p < 0.05 ทุก seed (ต้องผ่านทุกตัวพร้อมกัน จึงไม่ต้องปรับ Holm)
3. ความลึกถูกใช้จริง: loop@3 − loop@1 (น้ำหนักเดียวกัน) ≥ +3 จุด เฉลี่ย และ > 0 ทุก seed

ไม่ผ่านข้อใดข้อหนึ่ง = NO-GO. ผลที่ k 1–4, k 9–12 (ลึกกว่าที่เทรน), ms/token และค่า gate รายงานเพื่อดูประกอบเท่านั้น ไม่ใช้ตัดสิน
ข้อจำกัดที่รู้ก่อนรัน: ใช้ gate LR เดิม (Phase 1 gate เปิดแค่ 1.7%) เพื่อให้ต่างจาก Phase 1 แค่โจทย์อย่างเดียว ถ้า gate ไม่เปิดอีก จะสรุปได้แค่ว่า "recipe นี้ใช้ไม่ได้"

### ผล pointer chasing (รัน 2026-12-09 17:38–22:54, A30): **GO ตามเกณฑ์ที่ตั้งไว้** — แต่ยังไม่ได้คุม compute

รอบแรกเริ่มที่ 17:12 แต่เครื่องรีเซ็ตเองแบบกะทันหันตอน 17:23 จึงรันใหม่ทั้งหมดตอน 17:38 ผลที่ k 5–8 (800 ข้อต่อโมเดล):

| seed | twin | loop@1 | loop@2 | loop@3 | loop@3 − twin (ถูกคนเดียว loop/twin, p) | loop@3 − loop@1 |
|---|---|---|---|---|---|---|
| 0 | 94.2 | 53.9 | 98.2 | 99.4 | +5.1 (45/4, p=8e-10) | +45.5 |
| 1 | 94.0 | 63.5 | 98.8 | 99.6 | +5.6 (47/2, p=4e-12) | +36.1 |
| 2 | 94.2 | 51.5 | 98.5 | 98.9 | +4.6 (45/8, p=2e-7) | +47.4 |
| เฉลี่ย | 94.1 | 56.3 | 98.5 | 99.3 | **+5.1** | **+43.0** |

- k 1–4: ทุกแบบได้ 99.5–100. ที่ k 8: twin ได้ 80.5–83, loop@3 ได้ 97–99.5. ข้อผิดที่ k 5–8 ลดจาก 46/48/46 เหลือ 5/3/9 ข้อ
- **ความลึกถูกใช้จริง** (ต่างจาก Phase 1): พอปิดการวน (loop@1) k 7–8 ตกเหลือ 12–37%. gate เปิด 2.4–3.7% (Phase 1 เปิดแค่ 1.7%)
- **ไม่ต่อยอดเกินที่เทรน:** k 9–12 ได้ 0% ทุกแขน เพราะโมเดลเดินราว 7–8 ก้าวแล้วหยุด ไม่ว่าโจทย์จะสั่งกี่ก้าว
- ต้นทุน: loop@3 ช้ากว่าเดิม 38–87% (ms/token 85–103 เทียบกับ 55–62, เครื่องใช้ร่วมจึงมี noise). เวลาเทรน loop 47–51 นาที, twin 27–34 นาที
- loss spike: เกิดทั้งสองแขน (2–8 ครั้งต่อ run) ทำให้ gate LR ของ loop ลดเหลือ ~1e-6 ก่อนจบ

**ข้อควรระวังก่อนเชื่อผล GO:**
1. **ยังไม่ได้คุม compute:** loop ใช้ compute ต่อ step มากกว่าราว 1.7 เท่า แต่เทรนจำนวน step เท่ากัน. twin ยังไม่ลู่เข้า (dev eval_loss สุดท้าย 0.03–0.09 ส่วน loop อยู่ที่ 0.0002–0.01). twin ที่เทรนนานขึ้นอาจไล่ทันได้ (Kobkrit EP.8 พบว่าการเทรนนานขึ้นทำให้ข้อสรุปเปลี่ยน)
2. เกณฑ์ข้อ 1 ผ่านแบบเฉียดฉิว (+5.1 เทียบกับเกณฑ์ +5; seed 2 ได้ +4.6) เพราะ twin อยู่ใกล้เพดานแล้ว
3. โจทย์ synthetic บน 0.8B ไม่ได้เปลี่ยนข้อสรุปของ Phase 1 ว่า loop ไม่ช่วย benchmark ความรู้ cyber

ไฟล์: `results_hop/` (ผลราย item, `report.txt`, `runs/*/train_log.jsonl`, `run.json`); adapter อยู่บนเครื่อง A30 ที่ `/root/loop_surgery_eval/runs/hop_s*`

## ปิดโครงการ (2026-12-14)

ผู้ใช้สั่งปิดเรื่อง loop เพราะสิ่งที่สนใจคือ use case ของ LLM ใช้งานจริง ไม่ใช่โจทย์ synthetic. ข้อสรุปสุดท้าย: การต่อ loop เข้าโมเดลที่เทรนเสร็จแล้ว
ไม่ช่วยงานจริงในทุกชุดที่ลอง (Phase 1 cyber, วนบน base, bridge บน GSM8K, OpenThai และ repo bojieli 9B–80B). มีแค่ pointer chasing
ที่ loop ช่วยได้ แต่โจทย์นั้นบังคับให้ตอบทันทีโดยไม่ให้เขียนขั้นตอนคิด ซึ่งไม่ใช่วิธีที่ LLM ใช้งานจริง และยังไม่ได้คุม compute.
ถ้าจะกลับมาเรื่องนี้ ให้เริ่มจากโมเดลที่เทรนแบบวนมาตั้งแต่ pretrain แล้ววัดกับงานจริงของเรา ไม่ใช่ผ่าตัดโมเดลเดิม
