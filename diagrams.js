/*
 * PERSIAN386 — Publication-Grade Technical Diagrams (NeurIPS / Distill.pub Style)
 * Standalone module providing:
 *   1. Interactive Evaluation Pipeline SVG + Detailed Metrics Explainer (Act 1)
 *   2. 6 arXiv-Paper-Grade Interactive Model Architecture Figures (Act 2: v1..v24)
 */
(function (global) {
  'use strict';

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  /* =========================================================================
   * SHARED PAPER PALETTE (arXiv pastel fills + crisp dark technical strokes)
   * ========================================================================= */
  const PAL = {
    int16: { fill: '#DBEAFE', top: '#EFF6FF', side: '#BFDBFE', stroke: '#1D4ED8', text: '#1E3A8A' },
    int8:  { fill: '#F1F5F9', top: '#F8FAFC', side: '#E2E8F0', stroke: '#334155', text: '#0F172A' },
    nf4:   { fill: '#FEF3C7', top: '#FFFBEB', side: '#FDE68A', stroke: '#B45309', text: '#78350F' },
    attn:  { fill: '#EDE9FE', top: '#F5F3FF', side: '#DDD6FE', stroke: '#6D28D9', text: '#4C1D95' },
    gan:   { fill: '#D1FAE5', top: '#ECFDF5', side: '#A7F3D0', stroke: '#047857', text: '#064E3B' },
    vga:   { fill: '#FFE4E6', top: '#FFF1F2', side: '#FECDD3', stroke: '#BE123C', text: '#881337' },
    cond:  { fill: '#FFF7ED', top: '#FFFBEB', side: '#FFEDD5', stroke: '#C2410C', text: '#7C2D12' }
  };

  /* =========================================================================
   * PART 1: METRICS EXPLAINER & EVALUATION PIPELINE SVG (ACT 1)
   * Authentic to eval_metrics.py & metrics.json
   * ========================================================================= */
  const METRIC_SPECS = {
    fid: {
      key: 'fid',
      chartKey: 'c_int8_fid',
      branch: 'A',
      name: '386 INT8 FID (Legacy N=16 vs Oxford Persians)',
      shortName: 'FID ↓',
      direction: 'Lower is better',
      badgeColor: '#1D4ED8',
      badgeBg: '#EFF6FF',
      formula: 'FID = ‖μ_g − μ_r‖₂² + Tr(Σ_g + Σ_r − 2·(Σ_g Σ_r)^½)   [512-d ResNet18 pool]',
      plain: 'Measures how closely the distribution of generated cats matches real Oxford-IIIT Persian cat photos in frozen ImageNet ResNet18 feature space (512 dimensions, bicubic-resized to 224×224). Both the mean feature shift (‖μ_g − μ_r‖²) and the covariance shape mismatch (trace term) are penalized.',
      caveat: 'Why N=16 has a ~174 floor: With only 16 samples (4×4 grid) in 512 dimensions, the sample covariance matrix Σ_g has rank ≤ 15, creating an unavoidable finite-sample bias floor (~174 even when comparing 16 real photos against the rest of the real set!). We preserve N=16 FID for v1–v20 historical continuity, and added N=64 (8×8 grid) + Aligned FID for v20+.',
      benchmarks: [
        { label: 'v1 (32×32 blob)', val: '535.1', pct: 100, note: '118K INT8' },
        { label: 'v10 (4×4 Attn)', val: '259.5', pct: 48, note: '32×32 Q8.8' },
        { label: 'v19 (ESRGAN-64)', val: '229.8', pct: 43, note: '64×64 Q4.11' },
        { label: 'v20 (N=16 / N=64)', val: '248.1 / 181.6', pct: 34, note: 'Native 64×64 RF' },
        { label: 'Real-vs-Real Floor (N=16)', val: '~174', pct: 32, ref: true, note: 'Rank-15 floor' }
      ],
      extractVal: (it) => {
        if (!it) return '—';
        const c16 = it.c_int8_fid != null ? it.c_int8_fid.toFixed(1) : '—';
        const p16 = it.persian_fid != null ? it.persian_fid.toFixed(1) : '—';
        const extra = it.c_int8_fid64 != null ? ` · N=64: ${it.c_int8_fid64.toFixed(1)} (FP32 ${it.pt_fid64?.toFixed(1) ?? '—'})` : '';
        return `386 INT8: ${c16} · PyTorch FP32: ${p16}${extra}`;
      }
    },
    aligned_fid: {
      key: 'aligned_fid',
      chartKey: 'c_int8_aligned_fid',
      branch: 'A',
      name: 'Aligned FID (vs 1,202 Canonically Eye-Nose Aligned Persians)',
      shortName: 'Aligned FID ↓',
      direction: 'Lower is better',
      badgeColor: '#1D4ED8',
      badgeBg: '#EFF6FF',
      formula: 'Aligned FID = Fréchet(ResNet18(gen), ResNet18(data_v2/persian_aligned_64.npy))',
      plain: 'Same ResNet18 Fréchet Distance formula, but evaluated against our purified, canonically eye-and-nose aligned real Persian reference set (data_v2/, 1,202 ViT-verified faces at 64×64 / 128×128). Removes framing/crop noise from legacy Oxford crops so facial geometry and fur realism dominate the score.',
      caveat: 'Only defined for 64×64+ models (v12–v24). Pairing Aligned FID with N=64 (8×8 grids) cuts finite-sample variance dramatically: v20 reaches 145.53 (386 C-INT8) / 151.22 (PyTorch FP32).',
      benchmarks: [
        { label: 'v13 (64×64 SR)', val: '402.7', pct: 95, note: 'N=16' },
        { label: 'v17 (8×8 Attn)', val: '294.1', pct: 70, note: 'N=16' },
        { label: 'v19 (ESRGAN-64)', val: '249.8', pct: 59, note: 'N=16' },
        { label: 'v20 (N=16)', val: '223.6', pct: 53, note: 'Native 64×64' },
        { label: 'v20 (N=64, 8×8)', val: '145.5', pct: 34, ref: true, note: 'Low-variance N=64' }
      ],
      extractVal: (it) => {
        if (!it || it.c_int8_aligned_fid == null) return 'N/A (32×32 era, starts at v12)';
        const extra = it.c_int8_aligned_fid64 != null ? ` · N=64: ${it.c_int8_aligned_fid64.toFixed(1)} (FP32 ${it.pt_aligned_fid64?.toFixed(1) ?? '—'})` : '';
        return `386 INT8: ${it.c_int8_aligned_fid.toFixed(1)} · PyTorch FP32: ${it.pt_aligned_fid?.toFixed(1) ?? '—'}${extra}`;
      }
    },
    sim: {
      key: 'sim',
      chartKey: 'c_int8_sim',
      branch: 'A',
      name: 'Persian Cosine Similarity % (Unit-Sphere Alignment)',
      shortName: 'Sim % ↑',
      direction: 'Higher is better',
      badgeColor: '#1D4ED8',
      badgeBg: '#EFF6FF',
      formula: 'Sim % = (100 / N) · Σᵢ ⟨ eᵢ / ‖eᵢ‖₂ ,  μ̂_real ⟩    where μ̂_real = norm(mean(ê_r))',
      plain: 'Projects every generated cat into the 512-d ResNet18 unit hypersphere and measures its average cosine similarity to the normalized centroid μ̂_real of real Persian cat photos. Unlike FID, Sim % has zero small-N covariance rank bias and works reliably even on a single 4×4 grid.',
      caveat: 'Measures average "Persian-ness" of the samples, but ignores mode collapse (16 identical copies of one great cat would still score high). Always read Sim % alongside FID (diversity) and ViT P(Persian) (breed identity).',
      benchmarks: [
        { label: 'v1 (32×32 blob)', val: '62.6%', pct: 63, note: 'Blurry' },
        { label: 'v5 (Aligned 32×32)', val: '72.3%', pct: 72, note: 'First faces' },
        { label: 'v10 (4×4 Attn)', val: '83.9%', pct: 84, note: '32×32 peak' },
        { label: 'v19 (ESRGAN-64)', val: '84.5%', pct: 85, note: '64×64' },
        { label: 'v20 (Aligned Sim)', val: '86.5%', pct: 87, ref: true, note: 'N=64 C-INT8' }
      ],
      extractVal: (it) => {
        if (!it) return '—';
        const c = it.c_int8_sim != null ? it.c_int8_sim.toFixed(1) + '%' : '—';
        const p = it.persian_sim != null ? it.persian_sim.toFixed(1) + '%' : '—';
        const a = it.c_int8_aligned_sim != null ? ` · Aligned: ${it.c_int8_aligned_sim.toFixed(1)}%` : '';
        return `386 INT8: ${c} · PyTorch FP32: ${p}${a}`;
      }
    },
    vit_persian: {
      key: 'vit_persian',
      chartKey: 'c_int8_vit_persian',
      branch: 'B',
      name: 'ViT P(Persian) — 48-Breed Cat Classifier Confidence',
      shortName: 'P(Persian) ↑',
      direction: 'Higher is better (real ceiling 87.6%)',
      badgeColor: '#6D28D9',
      badgeBg: '#F5F3FF',
      formula: 'P(Persian) = (100 / N) · Σᵢ softmax(ViT-B/16(xᵢ))[idx="Persian"]   [48 breeds]',
      plain: 'Runs each generated cat through a completely independent frozen Vision Transformer (dima806/cat_breed_image_detection, ViT-B/16 fine-tuned on 48 cat breeds) and averages the softmax probability assigned specifically to the "Persian" breed class (class index 31).',
      caveat: 'This caught a huge blind spot! v19 looked sharp and had great FID, yet only scored 53.8% P(Persian) because AFHQv2 mixed generic domestic shorthairs into training. Curating 1,202 ViT-purified Persians in data_v2/ propelled v20 to 89.6% (N=64) — matching real Persian photos (87.6% ceiling)!',
      benchmarks: [
        { label: 'v1 (32×32 blob)', val: '3.1%', pct: 4, note: 'Not a cat' },
        { label: 'v17 (AFHQ mix)', val: '46.3%', pct: 50, note: 'Generic cats' },
        { label: 'v19 (ESRGAN-64)', val: '53.8%', pct: 58, note: 'Sharp, mixed breed' },
        { label: 'Real Persian Photos', val: '87.6%', pct: 95, ref: true, note: 'Ground-truth ceiling' },
        { label: 'v20 (N=64 / N=16)', val: '89.6% / 91.2%', pct: 97, note: '386 NF4 RF' }
      ],
      extractVal: (it) => {
        if (!it || it.c_int8_vit_persian == null) return '—';
        const extra = it.c_int8_vit_persian64 != null ? ` · N=64: ${it.c_int8_vit_persian64.toFixed(1)}% (FP32 ${it.pt_vit_persian64?.toFixed(1) ?? '—'}%)` : '';
        return `386 INT8: ${it.c_int8_vit_persian.toFixed(1)}% · PyTorch FP32: ${it.pt_vit_persian?.toFixed(1) ?? '—'}%${extra}`;
      }
    },
    lap_var: {
      key: 'lap_var',
      chartKey: 'c_int8_lap_var',
      branch: 'C',
      name: 'Sharpness (lap_var) — 3×3 Discrete Laplacian Variance',
      shortName: 'Sharpness ↑',
      direction: 'Higher = crisper fur/whiskers (real ~0.0285)',
      badgeColor: '#047857',
      badgeBg: '#ECFDF5',
      formula: 'lap_var = Var( K_lap * Y ),   K_lap = [[0,1,0],[1,-4,1],[0,1,0]],   Y = luma ∈ [0,1]',
      plain: 'Converts each tile to grayscale luminance [0,1], convolves with the standard 3×3 second-derivative Laplacian stencil, and takes the variance across all interior pixels. Directly quantifies genuine high-frequency edge energy — whiskers, eye catchlights, and individual Persian fur strands.',
      caveat: 'Only compare lap_var at the same resolution (32×32 naturally has higher pixel-to-pixel jump variance than 64×64). At 64×64, L1-trained SR (v13/v17) collapsed to ~0.0050 (muddy blur), whereas PatchGAN ESRGAN (v19: 0.0132) and native 64×64 RF (v20: 0.0141–0.0171) restored real fur texture toward the 0.0285 real-photo target.',
      benchmarks: [
        { label: 'v13 / v17 (L1 blurry SR)', val: '0.0050 / 0.0052', pct: 18, note: '64×64 muddy' },
        { label: 'v18 (Cascaded diff)', val: '0.0093', pct: 33, note: '64×64 noisy' },
        { label: 'v19 (ESRGAN-64)', val: '0.0132', pct: 46, note: 'PatchGAN fur' },
        { label: 'v20 (Native 64×64 RF)', val: '0.0141–0.0171', pct: 58, note: 'No SR needed' },
        { label: 'Real 64×64 Persians', val: '0.0285', pct: 100, ref: true, note: 'Real fur reference' }
      ],
      extractVal: (it) => {
        if (!it || it.c_int8_lap_var == null) return '—';
        return `386 INT8: ${it.c_int8_lap_var.toFixed(4)} · PyTorch FP32: ${it.pt_lap_var?.toFixed(4) ?? '—'} · Contrast std: ${it.c_int8_contrast_std?.toFixed(3) ?? '—'} (real ~0.246)`;
      }
    },
    ratio_2x2: {
      key: 'ratio_2x2',
      chartKey: null,
      branch: 'C',
      name: '2×2 Staircase Ratio & Contrast Std (Artifact Forensics)',
      shortName: '2×2 Ratio → 1.00',
      direction: '1.000 = isotropic natural pixels (>1.15 = blocky 2×2 upscaling)',
      badgeColor: '#047857',
      badgeBg: '#ECFDF5',
      formula: 'ratio_2x2 = mean(|Δ_across_2x2|) / mean(|Δ_within_2x2|),   contrast_std = σ(RGB)',
      plain: 'Compares average pixel differences across even/odd 2×2 block boundaries against differences inside each 2×2 cell. A naive nearest-neighbor 2× upscaler produces flat 2×2 blocks (within ≈ 0) with sharp steps on every even pixel (ratio >> 1.15). Also paired with global pixel contrast_std (real photos ≈ 0.246) to catch washed-out grey collapse.',
      caveat: 'In v12–v17, SRNet64 started from nearest-neighbor 2× upsampling and left a telltale 1.20–1.33 staircase signature. Switching to PixelShuffle 2× + Bilinear skip in v19 (0.998) and native 64×64 Space-to-Depth in v20 (1.012) completely eliminated 2×2 blockiness!',
      benchmarks: [
        { label: 'v14 (Nearest-2× SR)', val: '1.331', pct: 98, note: 'Severe 2×2 blocks' },
        { label: 'v17 (QAT SRNet64)', val: '1.202', pct: 74, note: 'Visible 2×2 grid' },
        { label: 'v18 (Cascaded diff)', val: '1.060', pct: 32, note: 'Mild' },
        { label: 'v20 (Native 64×64 RF)', val: '1.012', pct: 12, note: 'Clean native' },
        { label: 'v19 / Real Ideal', val: '0.998 / 1.000', pct: 6, ref: true, note: 'Isotropic 1.000' }
      ],
      extractVal: (it) => {
        if (!it || it.c_int8_2x2_ratio == null) return '—';
        return `2×2 Ratio: ${it.c_int8_2x2_ratio.toFixed(3)} (FP32 ${it.pt_2x2_ratio?.toFixed(3) ?? '—'}) · Contrast σ: ${it.c_int8_contrast_std?.toFixed(3) ?? '—'} (real ~0.246)`;
      }
    }
  };

  function renderEvalPipelineSvg(activeMetricKey) {
    const spec = METRIC_SPECS[activeMetricKey] || METRIC_SPECS.fid;
    const activeBranch = spec.branch; // 'A', 'B', or 'C'

    const opA = activeBranch === 'A' ? 1 : 0.44;
    const opB = activeBranch === 'B' ? 1 : 0.44;
    const opC = activeBranch === 'C' ? 1 : 0.44;
    const hi = (k) => k === activeMetricKey;

    let s = '';
    s += `<defs>
      <marker id="ev-arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#475569"/>
      </marker>
      <marker id="ev-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1D4ED8"/>
      </marker>
      <marker id="ev-arr-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#6D28D9"/>
      </marker>
      <marker id="ev-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#047857"/>
      </marker>
      <marker id="ev-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#D94826"/>
      </marker>
    </defs>`;

    // Paper background + subtle figure border
    s += `<rect x="0" y="0" width="960" height="390" fill="#FFFFFF"/>`;
    // Subtle branch lane backgrounds
    s += `<rect x="178" y="14" width="768" height="146" rx="4" fill="#F8FAFF" stroke="${activeBranch === 'A' ? '#93C5FD' : '#E2E8F0'}" stroke-width="${activeBranch === 'A' ? 1.4 : 0.9}" opacity="${opA}"/>`;
    s += `<rect x="178" y="170" width="768" height="92" rx="4" fill="#FAF8FF" stroke="${activeBranch === 'B' ? '#C4B5FD' : '#E2E8F0'}" stroke-width="${activeBranch === 'B' ? 1.4 : 0.9}" opacity="${opB}"/>`;
    s += `<rect x="178" y="272" width="768" height="106" rx="4" fill="#F5FDF9" stroke="${activeBranch === 'C' ? '#6EE7B7' : '#E2E8F0'}" stroke-width="${activeBranch === 'C' ? 1.4 : 0.9}" opacity="${opC}"/>`;

    // Branch lane tags
    s += `<text x="188" y="29" fill="#1D4ED8" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace" opacity="${opA}">BRANCH A · RESNET18 FEATURE GEOMETRY (512-d)</text>`;
    s += `<text x="188" y="185" fill="#6D28D9" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace" opacity="${opB}">BRANCH B · INDEPENDENT BREED CLASSIFIER (48 CAT BREEDS)</text>`;
    s += `<text x="188" y="287" fill="#047857" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace" opacity="${opC}">BRANCH C · PIXEL-SPACE HIGH-FREQUENCY &amp; ARTIFACT FORENSICS</text>`;

    // ---- LEFT INPUT COLUMN: Stacked Generated Grid + Real Reference Cylinder ----
    // 1. Stacked 4x4 / 8x8 Generated Grid (isometric stack of contact sheets)
    s += `<g class="eval-node" data-explain="fid">`;
    // Back sheets of stack
    s += `<rect x="34" y="66" width="82" height="82" rx="2" fill="#E2E8F0" stroke="#64748B" stroke-width="1"/>`;
    s += `<rect x="28" y="72" width="82" height="82" rx="2" fill="#F1F5F9" stroke="#475569" stroke-width="1"/>`;
    s += `<rect x="22" y="78" width="82" height="82" rx="2" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.3"/>`;
    // Mini 4x4 colored cat-portrait tiles inside front contact sheet
    const tileCols = ['#E8C59E','#D4A373','#F4ECE1','#C69B7B','#B8A99A','#E6CCB2','#DDA15E','#EDE0D4','#D6CCC2','#C8B6A6','#F3D5B5','#A4907C','#E3D5CA','#D5BDAF','#FAEDCD','#B08968'];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const tx = 26 + c * 18.5, ty = 82 + r * 18.5;
        s += `<rect x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" width="16" height="16" rx="1" fill="${tileCols[r * 4 + c]}" stroke="#94A3B8" stroke-width="0.5"/>`;
        // tiny cat-ear silhouette hint
        s += `<circle cx="${(tx + 8).toFixed(1)}" cy="${(ty + 9).toFixed(1)}" r="4.2" fill="#FFFFFF" opacity="0.48"/>`;
      }
    }
    s += `<text x="64" y="175" text-anchor="middle" fill="#0F172A" font-size="10" font-weight="700" font-family="IBM Plex Sans, sans-serif">Generated Grid</text>`;
    s += `<text x="64" y="188" text-anchor="middle" fill="#475569" font-size="8.5" font-family="IBM Plex Mono, monospace">N=16 (4×4) / N=64 (8×8)</text>`;
    s += `<text x="64" y="200" text-anchor="middle" fill="#64748B" font-size="8" font-family="IBM Plex Mono, monospace">32² / 64² / 128² RGB</text>`;
    s += `</g>`;

    // 2. Real Photo Reference Database Cylinder (bottom-left)
    s += `<g class="eval-node" data-explain="aligned_fid" opacity="${activeBranch === 'A' ? 1 : 0.65}">`;
    s += `<path d="M 24 252 L 24 316 A 42 11 0 0 0 108 316 L 108 252 Z" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.25"/>`;
    s += `<ellipse cx="66" cy="252" rx="42" ry="11" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.25"/>`;
    s += `<path d="M 24 274 A 42 11 0 0 0 108 274" fill="none" stroke="#93C5FD" stroke-width="1" stroke-dasharray="3,2"/>`;
    s += `<path d="M 24 295 A 42 11 0 0 0 108 295" fill="none" stroke="#93C5FD" stroke-width="1" stroke-dasharray="3,2"/>`;
    s += `<text x="66" y="272" text-anchor="middle" fill="#1E3A8A" font-size="8.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Oxford Real (200)</text>`;
    s += `<text x="66" y="292" text-anchor="middle" fill="#1E3A8A" font-size="8.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Aligned v2 (1,202)</text>`;
    s += `<text x="66" y="313" text-anchor="middle" fill="#1D4ED8" font-size="7.8" font-family="IBM Plex Mono, monospace">.eval_ref_cache</text>`;
    s += `<text x="66" y="342" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Real Persian Refs</text>`;
    s += `<text x="66" y="354" text-anchor="middle" fill="#64748B" font-size="8" font-family="IBM Plex Mono, monospace">(μ_r, Σ_r, μ̂_r)</text>`;
    s += `</g>`;

    // ---- DISTRIBUTION BUS FROM GENERATED GRID TO 3 BRANCHES ----
    // To Branch A
    s += `<path d="M 114 116 C 145 116, 146 84, 194 84" fill="none" stroke="${activeBranch === 'A' ? '#1D4ED8' : '#94A3B8'}" stroke-width="${activeBranch === 'A' ? 2 : 1.25}" marker-end="url(#${activeBranch === 'A' ? 'ev-arr-blue' : 'ev-arr-slate'})"/>`;
    // From Real Ref Cylinder into Branch A
    s += `<path d="M 108 282 C 154 282, 152 108, 194 108" fill="none" stroke="${activeBranch === 'A' ? '#1D4ED8' : '#94A3B8'}" stroke-width="${activeBranch === 'A' ? 1.5 : 1}" stroke-dasharray="4,3" marker-end="url(#${activeBranch === 'A' ? 'ev-arr-blue' : 'ev-arr-slate'})" opacity="${opA}"/>`;
    // To Branch B
    s += `<path d="M 114 126 C 148 126, 142 222, 194 222" fill="none" stroke="${activeBranch === 'B' ? '#6D28D9' : '#94A3B8'}" stroke-width="${activeBranch === 'B' ? 2 : 1.25}" marker-end="url(#${activeBranch === 'B' ? 'ev-arr-violet' : 'ev-arr-slate'})"/>`;
    // To Branch C
    s += `<path d="M 114 136 C 142 136, 134 326, 194 326" fill="none" stroke="${activeBranch === 'C' ? '#047857' : '#94A3B8'}" stroke-width="${activeBranch === 'C' ? 2 : 1.25}" marker-end="url(#${activeBranch === 'C' ? 'ev-arr-green' : 'ev-arr-slate'})"/>`;

    // =========================================================================
    // BRANCH A: ResNet18 Trapezoid -> 512-d Pool -> Gaussian Overlap (FID) + Unit Sphere (Sim)
    // =========================================================================
    s += `<g opacity="${opA}">`;
    // Tapered Trapezoid for ResNet18
    s += `<g class="eval-node" data-explain="fid">`;
    s += `<polygon points="198,52 332,68 332,126 198,142" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.35"/>`;
    // Subtle internal conv-stage dividers
    s += `<line x1="234" y1="56.5" x2="234" y2="137.5" stroke="#93C5FD" stroke-width="0.9"/>`;
    s += `<line x1="270" y1="61" x2="270" y2="133" stroke="#93C5FD" stroke-width="0.9"/>`;
    s += `<line x1="304" y1="65" x2="304" y2="129" stroke="#93C5FD" stroke-width="0.9"/>`;
    s += `<text x="260" y="90" text-anchor="middle" fill="#1E3A8A" font-size="10.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Frozen ResNet18</text>`;
    s += `<text x="260" y="104" text-anchor="middle" fill="#1D4ED8" font-size="8.2" font-family="IBM Plex Mono, monospace">Bicubic 224² → fc=Id</text>`;
    s += `<text x="260" y="117" text-anchor="middle" fill="#3B82F6" font-size="7.8" font-family="IBM Plex Mono, monospace">ImageNet-1K weights</text>`;
    s += `</g>`;

    // 512-d Feature Vector Bar
    s += `<line x1="332" y1="97" x2="354" y2="97" stroke="#1D4ED8" stroke-width="1.4" marker-end="url(#ev-arr-blue)"/>`;
    s += `<rect x="358" y="69" width="24" height="56" rx="2" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.25"/>`;
    for (let k = 0; k < 7; k++) {
      s += `<line x1="362" y1="${76 + k * 7}" x2="378" y2="${76 + k * 7}" stroke="#60A5FA" stroke-width="1.8"/>`;
    }
    s += `<text x="370" y="138" text-anchor="middle" fill="#1E3A8A" font-size="8" font-weight="600" font-family="IBM Plex Mono, monospace">512-d</text>`;

    // Split from 512-d to Top (Gaussian FID) and Bottom (Unit Sphere Sim)
    s += `<path d="M 382 86 C 402 86, 402 64, 424 64" fill="none" stroke="${hi('fid') || hi('aligned_fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('fid') || hi('aligned_fid') ? 2 : 1.3}" marker-end="url(#${hi('fid') || hi('aligned_fid') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<path d="M 382 110 C 402 110, 402 128, 424 128" fill="none" stroke="${hi('sim') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('sim') ? 2 : 1.3}" marker-end="url(#${hi('sim') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;

    // TOP SUB-BRANCH: Overlapping Gaussian Ellipses (μ_g, Σ_g) vs (μ_r, Σ_r)
    const fidHi = hi('fid') || hi('aligned_fid');
    s += `<g class="eval-node" data-explain="fid">`;
    s += `<rect x="428" y="34" width="212" height="58" rx="4" fill="#FFFFFF" stroke="${fidHi ? '#D94826' : '#93C5FD'}" stroke-width="${fidHi ? 2 : 1.2}"/>`;
    // Real Gaussian ellipse (blue)
    s += `<ellipse cx="476" cy="64" rx="34" ry="18" transform="rotate(-12 476 64)" fill="#DBEAFE" fill-opacity="0.65" stroke="#1D4ED8" stroke-width="1.2"/>`;
    s += `<circle cx="476" cy="64" r="2.5" fill="#1D4ED8"/>`;
    // Gen Gaussian ellipse (amber)
    s += `<ellipse cx="510" cy="60" rx="28" ry="15" transform="rotate(14 510 60)" fill="#FFEDD5" fill-opacity="0.68" stroke="#D94826" stroke-width="1.2" stroke-dasharray="3,2"/>`;
    s += `<circle cx="510" cy="60" r="2.5" fill="#D94826"/>`;
    // Mean vector line
    s += `<line x1="478" y1="64" x2="508" y2="60" stroke="#0F172A" stroke-width="1.2"/>`;
    s += `<text x="588" y="55" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Fréchet Distance</text>`;
    s += `<text x="588" y="69" text-anchor="middle" fill="#334155" font-size="8" font-family="IBM Plex Mono, monospace">‖μ_g−μ_r‖² + Tr(Σ)</text>`;
    s += `<text x="588" y="82" text-anchor="middle" fill="#64748B" font-size="7.4" font-family="IBM Plex Mono, monospace">eigh(Σ₁^½ Σ₂ Σ₁^½)</text>`;
    s += `</g>`;

    // FID & Aligned FID Output Pills
    s += `<line x1="640" y1="53" x2="668" y2="53" stroke="${hi('fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('fid') ? 2 : 1.2}" marker-end="url(#${hi('fid') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<line x1="640" y1="76" x2="668" y2="76" stroke="${hi('aligned_fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('aligned_fid') ? 2 : 1.2}" marker-end="url(#${hi('aligned_fid') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;

    s += `<g class="eval-node" data-explain="fid">`;
    s += `<rect x="672" y="38" width="260" height="26" rx="13" fill="${hi('fid') ? '#1D4ED8' : '#EFF6FF'}" stroke="${hi('fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('fid') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="54.5" text-anchor="middle" fill="${hi('fid') ? '#FFFFFF' : '#1E3A8A'}" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace">FID ↓  (Oxford · N=16 floor ~174 · N=64)</text>`;
    s += `</g>`;

    s += `<g class="eval-node" data-explain="aligned_fid">`;
    s += `<rect x="672" y="68" width="260" height="26" rx="13" fill="${hi('aligned_fid') ? '#1D4ED8' : '#EFF6FF'}" stroke="${hi('aligned_fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('aligned_fid') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="84.5" text-anchor="middle" fill="${hi('aligned_fid') ? '#FFFFFF' : '#1E3A8A'}" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace">Aligned FID ↓  (data_v2 · v20: 145.5)</text>`;
    s += `</g>`;

    // BOTTOM SUB-BRANCH: Unit-Sphere Cosine Angle Arc
    s += `<g class="eval-node" data-explain="sim">`;
    s += `<rect x="428" y="100" width="212" height="52" rx="4" fill="#FFFFFF" stroke="${hi('sim') ? '#D94826' : '#93C5FD'}" stroke-width="${hi('sim') ? 2 : 1.2}"/>`;
    // Unit circle glyph
    s += `<circle cx="468" cy="126" r="19" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1" stroke-dasharray="2,2"/>`;
    // Centroid vector (blue) & sample vector (amber)
    s += `<line x1="468" y1="126" x2="485" y2="117" stroke="#1D4ED8" stroke-width="1.6"/>`;
    s += `<line x1="468" y1="126" x2="486" y2="131" stroke="#D94826" stroke-width="1.6"/>`;
    // Angle arc
    s += `<path d="M 479 120.5 A 11 11 0 0 1 480 129.5" fill="none" stroke="#0F172A" stroke-width="1.1"/>`;
    s += `<text x="560" y="121" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Unit-Sphere Cosine</text>`;
    s += `<text x="560" y="135" text-anchor="middle" fill="#334155" font-size="8.2" font-family="IBM Plex Mono, monospace">cos(ê_g, μ̂_r) · 100%</text>`;
    s += `<text x="560" y="146" text-anchor="middle" fill="#64748B" font-size="7.4" font-family="IBM Plex Mono, monospace">zero small-N rank bias</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="126" x2="668" y2="126" stroke="${hi('sim') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('sim') ? 2 : 1.2}" marker-end="url(#${hi('sim') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<g class="eval-node" data-explain="sim">`;
    s += `<rect x="672" y="113" width="260" height="26" rx="13" fill="${hi('sim') ? '#1D4ED8' : '#EFF6FF'}" stroke="${hi('sim') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('sim') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="129.5" text-anchor="middle" fill="${hi('sim') ? '#FFFFFF' : '#1E3A8A'}" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace">Persian Sim % ↑  (v1: 62.6% → v20: 86.5%)</text>`;
    s += `</g>`;
    s += `</g>`;

    // =========================================================================
    // BRANCH B: ViT-B/16 Patchify -> Transformer Prism -> 48-Breed Softmax Bars
    // =========================================================================
    s += `<g opacity="${opB}">`;
    // 16x16 Patch Token Grid
    s += `<g class="eval-node" data-explain="vit_persian">`;
    s += `<rect x="198" y="196" width="54" height="54" rx="2" fill="#EDE9FE" stroke="#6D28D9" stroke-width="1.25"/>`;
    for (let k = 1; k < 4; k++) {
      s += `<line x1="${198 + k * 13.5}" y1="196" x2="${198 + k * 13.5}" y2="250" stroke="#A78BFA" stroke-width="0.8"/>`;
      s += `<line x1="198" y1="${196 + k * 13.5}" x2="252" y2="${196 + k * 13.5}" stroke="#A78BFA" stroke-width="0.8"/>`;
    }
    s += `<text x="225" y="259" text-anchor="middle" fill="#4C1D95" font-size="7.6" font-family="IBM Plex Mono, monospace">16×16 Patch</text>`;

    s += `<line x1="252" y1="223" x2="274" y2="223" stroke="#6D28D9" stroke-width="1.35" marker-end="url(#ev-arr-violet)"/>`;

    // Stacked Transformer Encoder Prism (3 layered parallelograms/cards)
    s += `<rect x="288" y="191" width="136" height="54" rx="3" fill="#DDD6FE" stroke="#6D28D9" stroke-width="1"/>`;
    s += `<rect x="283" y="195" width="136" height="54" rx="3" fill="#EDE9FE" stroke="#6D28D9" stroke-width="1"/>`;
    s += `<rect x="278" y="199" width="136" height="54" rx="3" fill="#F5F3FF" stroke="#6D28D9" stroke-width="1.35"/>`;
    s += `<text x="346" y="218" text-anchor="middle" fill="#4C1D95" font-size="10.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">Frozen ViT-B/16</text>`;
    s += `<text x="346" y="232" text-anchor="middle" fill="#6D28D9" font-size="7.8" font-family="IBM Plex Mono, monospace">dima806/cat_breed_image</text>`;
    s += `<text x="346" y="244" text-anchor="middle" fill="#7C3AED" font-size="7.6" font-family="IBM Plex Mono, monospace">48-class breed classifier</text>`;

    s += `<line x1="424" y1="223" x2="448" y2="223" stroke="${hi('vit_persian') ? '#D94826' : '#6D28D9'}" stroke-width="${hi('vit_persian') ? 2 : 1.35}" marker-end="url(#${hi('vit_persian') ? 'ev-arr-amber' : 'ev-arr-violet'})"/>`;

    // Softmax Bar Chart Glyph
    s += `<rect x="452" y="194" width="188" height="58" rx="4" fill="#FFFFFF" stroke="${hi('vit_persian') ? '#D94826' : '#C4B5FD'}" stroke-width="${hi('vit_persian') ? 2 : 1.2}"/>`;
    // Mini horizontal bars
    s += `<text x="462" y="209" fill="#4C1D95" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">Persian</text>`;
    s += `<rect x="514" y="201" width="106" height="9" rx="1.5" fill="#7C3AED"/>`;
    s += `<text x="625" y="209" fill="#4C1D95" font-size="7.5" font-weight="700" font-family="IBM Plex Mono, monospace">89.6%</text>`;
    s += `<text x="462" y="224" fill="#64748B" font-size="7.6" font-family="IBM Plex Mono, monospace">Ragdoll</text>`;
    s += `<rect x="514" y="216" width="16" height="7" rx="1.5" fill="#CBD5E1"/>`;
    s += `<text x="462" y="237" fill="#64748B" font-size="7.6" font-family="IBM Plex Mono, monospace">Birman</text>`;
    s += `<rect x="514" y="230" width="10" height="7" rx="1.5" fill="#CBD5E1"/>`;
    s += `<text x="462" y="248" fill="#94A3B8" font-size="7.2" font-family="IBM Plex Mono, monospace">45 other breeds → softmax[31]</text>`;

    s += `<line x1="640" y1="223" x2="668" y2="223" stroke="${hi('vit_persian') ? '#D94826' : '#6D28D9'}" stroke-width="${hi('vit_persian') ? 2 : 1.3}" marker-end="url(#${hi('vit_persian') ? 'ev-arr-amber' : 'ev-arr-violet'})"/>`;

    // Output pill
    s += `<rect x="672" y="206" width="260" height="34" rx="17" fill="${hi('vit_persian') ? '#6D28D9' : '#F5F3FF'}" stroke="${hi('vit_persian') ? '#D94826' : '#6D28D9'}" stroke-width="${hi('vit_persian') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="220.5" text-anchor="middle" fill="${hi('vit_persian') ? '#FFFFFF' : '#4C1D95'}" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace">ViT P(Persian) ↑</text>`;
    s += `<text x="802" y="233" text-anchor="middle" fill="${hi('vit_persian') ? '#EDE9FE' : '#6D28D9'}" font-size="7.8" font-family="IBM Plex Mono, monospace">Real 87.6% · v19 53.8% · v20 89.6%</text>`;
    s += `</g>`;
    s += `</g>`;

    // =========================================================================
    // BRANCH C: 3x3 Laplacian Kernel Stencil + 2x2 Staircase Grid Probe
    // =========================================================================
    s += `<g opacity="${opC}">`;
    // Grayscale Luma converter badge
    s += `<rect x="198" y="304" width="66" height="44" rx="3" fill="#D1FAE5" stroke="#047857" stroke-width="1.25"/>`;
    s += `<text x="231" y="323" text-anchor="middle" fill="#064E3B" font-size="9" font-weight="700" font-family="IBM Plex Sans, sans-serif">Pixel Ops</text>`;
    s += `<text x="231" y="336" text-anchor="middle" fill="#047857" font-size="7.6" font-family="IBM Plex Mono, monospace">[0, 1] RGB/Y</text>`;

    // Split to Top (3x3 Laplacian) and Bottom (2x2 Grid Probe)
    s += `<path d="M 264 316 C 282 316, 282 308, 298 308" fill="none" stroke="${hi('lap_var') ? '#D94826' : '#047857'}" stroke-width="${hi('lap_var') ? 2 : 1.25}" marker-end="url(#${hi('lap_var') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;
    s += `<path d="M 264 336 C 282 336, 282 350, 298 350" fill="none" stroke="${hi('ratio_2x2') ? '#D94826' : '#047857'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.25}" marker-end="url(#${hi('ratio_2x2') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;

    // TOP: 3x3 Laplacian Stencil + Sparkline
    s += `<g class="eval-node" data-explain="lap_var">`;
    s += `<rect x="302" y="290" width="338" height="38" rx="4" fill="#FFFFFF" stroke="${hi('lap_var') ? '#D94826' : '#6EE7B7'}" stroke-width="${hi('lap_var') ? 2 : 1.2}"/>`;
    // 3x3 Kernel mini matrix
    const kVals = ['0','+1','0','+1','-4','+1','0','+1','0'];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const kx = 310 + c * 14, ky = 294 + r * 10;
        const isC = r === 1 && c === 1;
        s += `<rect x="${kx}" y="${ky}" width="13.5" height="9.5" fill="${isC ? '#047857' : '#ECFDF5'}" stroke="#047857" stroke-width="0.6"/>`;
        s += `<text x="${kx + 6.75}" y="${ky + 7.2}" text-anchor="middle" fill="${isC ? '#FFFFFF' : '#064E3B'}" font-size="6.8" font-weight="700" font-family="IBM Plex Mono, monospace">${kVals[r * 3 + c]}</text>`;
      }
    }
    // Fur HF waveform sparkline
    s += `<path d="M 365 310 L 372 300 L 378 318 L 384 297 L 390 320 L 396 302 L 402 315 L 408 308 L 414 311" fill="none" stroke="#047857" stroke-width="1.4"/>`;
    s += `<text x="530" y="306" text-anchor="middle" fill="#0F172A" font-size="9.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">3×3 Laplacian Variance (HF Fur/Whiskers)</text>`;
    s += `<text x="530" y="319" text-anchor="middle" fill="#047857" font-size="7.8" font-family="IBM Plex Mono, monospace">Var(K_lap * Y) · blurry v17: 0.0052 → v20: 0.0171</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="309" x2="668" y2="309" stroke="${hi('lap_var') ? '#D94826' : '#047857'}" stroke-width="${hi('lap_var') ? 2 : 1.25}" marker-end="url(#${hi('lap_var') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;
    s += `<g class="eval-node" data-explain="lap_var">`;
    s += `<rect x="672" y="295" width="260" height="27" rx="13.5" fill="${hi('lap_var') ? '#047857' : '#ECFDF5'}" stroke="${hi('lap_var') ? '#D94826' : '#047857'}" stroke-width="${hi('lap_var') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="312" text-anchor="middle" fill="${hi('lap_var') ? '#FFFFFF' : '#064E3B'}" font-size="9.3" font-weight="700" font-family="IBM Plex Mono, monospace">Sharpness (lap_var) ↑ · Real 0.0285</text>`;
    s += `</g>`;

    // BOTTOM: 2x2 Staircase Grid Probe + Contrast Std
    s += `<g class="eval-node" data-explain="ratio_2x2">`;
    s += `<rect x="302" y="333" width="338" height="38" rx="4" fill="#FFFFFF" stroke="${hi('ratio_2x2') ? '#D94826' : '#6EE7B7'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.2}"/>`;
    // 4x4 pixel grid showing two 2x2 blocks (within vs across boundary)
    s += `<rect x="312" y="338" width="28" height="28" fill="#ECFDF5" stroke="#047857" stroke-width="1"/>`;
    s += `<line x1="326" y1="338" x2="326" y2="366" stroke="#D94826" stroke-width="1.8"/>`;
    s += `<line x1="312" y1="352" x2="340" y2="352" stroke="#D94826" stroke-width="1.8"/>`;
    s += `<line x1="319" y1="338" x2="319" y2="366" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<line x1="333" y1="338" x2="333" y2="366" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<line x1="312" y1="345" x2="340" y2="345" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<line x1="312" y1="359" x2="340" y2="359" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<text x="494" y="349" text-anchor="middle" fill="#0F172A" font-size="9.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">2×2 Staircase Probe &amp; Global Contrast σ</text>`;
    s += `<text x="494" y="362" text-anchor="middle" fill="#047857" font-size="7.8" font-family="IBM Plex Mono, monospace">|Δ_across| / |Δ_within| · v17: 1.20 → v19/v20: 1.00</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="352" x2="668" y2="352" stroke="${hi('ratio_2x2') ? '#D94826' : '#047857'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.25}" marker-end="url(#${hi('ratio_2x2') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;
    s += `<g class="eval-node" data-explain="ratio_2x2">`;
    s += `<rect x="672" y="338" width="260" height="27" rx="13.5" fill="${hi('ratio_2x2') ? '#047857' : '#ECFDF5'}" stroke="${hi('ratio_2x2') ? '#D94826' : '#047857'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="355" text-anchor="middle" fill="${hi('ratio_2x2') ? '#FFFFFF' : '#064E3B'}" font-size="9.3" font-weight="700" font-family="IBM Plex Mono, monospace">2×2 Ratio → 1.00 · contrast_std</text>`;
    s += `</g>`;
    s += `</g>`;

    return s;
  }

  function renderMetricExplainer(container, activeKey, activeIter, onSelectMetric) {
    if (!container) return;
    const key = METRIC_SPECS[activeKey] ? activeKey : 'fid';
    const spec = METRIC_SPECS[key];

    const tabsHtml = Object.values(METRIC_SPECS).map(m =>
      `<button class="p-btn${m.key === key ? ' active' : ''}" data-mkey="${m.key}">${esc(m.shortName)}</button>`
    ).join('');

    const barsHtml = spec.benchmarks.map(b => `
      <div class="mx-bar-row${b.ref ? ' is-ref' : ''}">
        <span class="mx-bar-lbl">${esc(b.label)}</span>
        <div class="mx-bar-track"><div class="mx-bar-fill" style="width:${b.pct}%;background:${b.ref ? '#D94826' : spec.badgeColor};"></div></div>
        <span class="mx-bar-val">${esc(b.val)}</span>
        <span class="mx-bar-note">${esc(b.note)}</span>
      </div>
    `).join('');

    const curValText = activeIter ? `${esc(activeIter.id)}: ${esc(spec.extractVal(activeIter))}` : 'Select a generation above';

    container.innerHTML = `
      <div class="mx-head">
        <div>
          <span class="mono" style="font-size:0.72rem;font-weight:700;color:var(--amber);letter-spacing:0.05em;">FIG. 1 · EVALUATION PIPELINE (eval_metrics.py)</span>
          <div style="font-size:0.78rem;color:var(--ink-2);">Click any branch or pill below to highlight its exact computation path, formula, and real-photo benchmark.</div>
        </div>
        <div class="row" style="gap:0.35rem;">
          <div class="row" id="mx-tabs">${tabsHtml}</div>
          <button class="p-btn" id="mx-close-btn" title="Collapse metrics explainer">Hide ×</button>
        </div>
      </div>

      <svg class="mx-svg" id="eval-pipeline-svg" viewBox="0 0 960 390" preserveAspectRatio="xMidYMid meet">
        ${renderEvalPipelineSvg(key)}
      </svg>

      <div class="mx-card">
        <div class="mx-card-top">
          <div>
            <span class="mx-badge" style="background:${spec.badgeBg};color:${spec.badgeColor};border-color:${spec.badgeColor};">BRANCH ${spec.branch}</span>
            <strong style="font-size:0.92rem;margin-left:0.4rem;">${esc(spec.name)}</strong>
          </div>
          <span class="mono" style="font-size:0.74rem;color:var(--ink-2);">${esc(spec.direction)}</span>
        </div>

        <div class="mx-formula mono">${esc(spec.formula)}</div>

        <div class="mx-cols">
          <div>
            <p class="mx-p">${esc(spec.plain)}</p>
            <p class="mx-caveat"><strong>Methodological Note:</strong> ${esc(spec.caveat)}</p>
            <div class="mx-cur mono"><strong>Inspected Generation →</strong> ${curValText}</div>
          </div>
          <div class="mx-bench">
            <div class="mono" style="font-size:0.7rem;font-weight:700;color:var(--ink-2);margin-bottom:0.35rem;text-transform:uppercase;">Reference Benchmarks &amp; Milestones</div>
            ${barsHtml}
          </div>
        </div>
      </div>
    `;

    container.querySelectorAll('#mx-tabs .p-btn').forEach(b => {
      b.addEventListener('click', () => onSelectMetric(b.dataset.mkey));
    });
    container.querySelectorAll('#eval-pipeline-svg .eval-node').forEach(g => {
      g.addEventListener('click', () => onSelectMetric(g.dataset.explain));
    });
    const closeBtn = container.querySelector('#mx-close-btn');
    if (closeBtn) {
      closeBtn.addEventListener('click', () => onSelectMetric(null));
    }
  }

  /* =========================================================================
   * PART 2: NEURIPS / ARXIV-PAPER-GRADE MODEL ARCHITECTURE DIAGRAMS (ACT 2)
   * Shared geometric primitives: 3D isometric tensor slabs, tapered trapezoids,
   * 3D PixelUnshuffle/PixelShuffle folding prisms, curved skip bridges with
   * concat/residual glyphs, multi-head attention diamonds, conditioning rails,
   * and zoomed micro-block inset panels.
   * ========================================================================= */

  function svgDefs(uid) {
    return `<defs>
      <marker id="arx-arr-${uid}" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto">
        <path d="M 0 1.4 L 8.5 5 L 0 8.6 z" fill="#334155"/>
      </marker>
      <marker id="arx-arr-skip-${uid}" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748B"/>
      </marker>
      <marker id="arx-arr-cond-${uid}" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#C2410C"/>
      </marker>
      <marker id="arx-arr-gan-${uid}" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#047857"/>
      </marker>
      <filter id="arx-shadow-${uid}" x="-10%" y="-10%" width="125%" height="125%">
        <feDropShadow dx="1" dy="2" stdDeviation="1.6" flood-color="#0F172A" flood-opacity="0.08"/>
      </filter>
    </defs>`;
  }

  /**
   * 3D Isometric Tensor Slab
   * (cx, cy) = center of front face; w = channel thickness; h = spatial height;
   * dx/dy = isometric extrusion depth.
   */
  function isoSlab(o) {
    const pal = PAL[o.pal || 'int8'];
    const w = o.w, h = o.h;
    const x = o.cx - w / 2, y = o.cy - h / 2;
    const dx = o.dx != null ? o.dx : Math.min(14, Math.max(7, w * 0.34));
    const dy = o.dy != null ? o.dy : Math.round(dx * 0.65);

    let g = `<g class="arx-node" data-nid="${esc(o.id)}">`;
    // Top face
    g += `<polygon class="arx-shape" points="${x},${y} ${x + dx},${y - dy} ${x + w + dx},${y - dy} ${x + w},${y}" fill="${pal.top}" stroke="${pal.stroke}" stroke-width="1.15" stroke-linejoin="round"/>`;
    // Right face
    g += `<polygon class="arx-shape" points="${x + w},${y} ${x + w + dx},${y - dy} ${x + w + dx},${y + h - dy} ${x + w},${y + h}" fill="${pal.side}" stroke="${pal.stroke}" stroke-width="1.15" stroke-linejoin="round"/>`;
    // Front face
    g += `<rect class="arx-shape" x="${x}" y="${y}" width="${w}" height="${h}" fill="${pal.fill}" stroke="${pal.stroke}" stroke-width="1.25" stroke-linejoin="round"/>`;

    // Subtle channel-slice lines on front face if wide
    if (w >= 20) {
      const slices = w >= 36 ? 3 : 2;
      for (let i = 1; i <= slices; i++) {
        const sx = x + (w * i) / (slices + 1);
        g += `<line x1="${sx.toFixed(1)}" y1="${y + 2}" x2="${sx.toFixed(1)}" y2="${y + h - 2}" stroke="${pal.stroke}" stroke-width="0.55" opacity="0.28"/>`;
      }
    }
    // Optional residual badge inside front face
    if (o.badge) {
      g += `<text x="${o.cx}" y="${o.cy + 3.5}" text-anchor="middle" fill="${pal.text}" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.badge)}</text>`;
    }
    // Top spatial label
    if (o.topLbl) {
      g += `<text x="${o.cx + dx * 0.35}" y="${y - dy - 5}" text-anchor="middle" fill="#0F172A" font-size="8.6" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.topLbl)}</text>`;
    }
    // Bottom channel/title labels
    if (o.botLbl) {
      g += `<text x="${o.cx + 2}" y="${y + h + 13}" text-anchor="middle" fill="${pal.text}" font-size="8.4" font-weight="700" font-family="IBM Plex Sans, sans-serif">${esc(o.botLbl)}</text>`;
    }
    if (o.botSub) {
      g += `<text x="${o.cx + 2}" y="${y + h + 24}" text-anchor="middle" fill="#64748B" font-size="7.6" font-family="IBM Plex Mono, monospace">${esc(o.botSub)}</text>`;
    }
    g += `</g>`;
    return g;
  }

  /**
   * Tapered Pooling (down) or Upsampling (up) Trapezoid
   */
  function trapezoidOp(o) {
    const pal = PAL[o.pal || 'int8'];
    const x1 = o.cx - o.w / 2, x2 = o.cx + o.w / 2;
    const hl = o.hLeft / 2, hr = o.hRight / 2;
    let g = `<g class="arx-node" data-nid="${esc(o.id)}">`;
    g += `<polygon class="arx-shape" points="${x1},${o.cy - hl} ${x2},${o.cy - hr} ${x2},${o.cy + hr} ${x1},${o.cy + hl}" fill="${pal.top}" stroke="${pal.stroke}" stroke-width="1.15" stroke-linejoin="round"/>`;
    g += `<text x="${o.cx}" y="${o.cy + 3}" text-anchor="middle" fill="${pal.text}" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.glyph)}</text>`;
    if (o.sub) {
      g += `<text x="${o.cx}" y="${o.cy + Math.max(hl, hr) + 12}" text-anchor="middle" fill="#64748B" font-size="7.3" font-family="IBM Plex Mono, monospace">${esc(o.sub)}</text>`;
    }
    g += `</g>`;
    return g;
  }

  /**
   * 3D Folding / Unfolding Prism (PixelUnshuffle 2x2 or PixelShuffle 2x2)
   */
  function foldPrism(o) {
    const pal = PAL[o.pal || 'int16'];
    const unshuffle = o.mode === 'unshuffle'; // tall->compact vs compact->tall
    const x1 = o.cx - 24, x2 = o.cx + 24;
    const hL = unshuffle ? 78 : 42;
    const hR = unshuffle ? 42 : 78;
    let g = `<g class="arx-node" data-nid="${esc(o.id)}">`;
    // Connecting folding body
    g += `<polygon class="arx-shape" points="${x1},${o.cy - hL / 2} ${x2},${o.cy - hR / 2} ${x2},${o.cy + hR / 2} ${x1},${o.cy + hL / 2}" fill="${pal.fill}" stroke="${pal.stroke}" stroke-width="1.25" stroke-linejoin="round"/>`;
    // 2x2 spatial grid lines on tall side, 4-slice channel lines on compact side
    const tallX = unshuffle ? x1 : x2;
    const compX = unshuffle ? x2 : x1;
    const dir = unshuffle ? 1 : -1;
    g += `<rect x="${tallX - (unshuffle ? 6 : 0)}" y="${o.cy - 39}" width="6" height="78" fill="${pal.top}" stroke="${pal.stroke}" stroke-width="1"/>`;
    g += `<line x1="${tallX - (unshuffle ? 6 : 0)}" y1="${o.cy}" x2="${tallX + (unshuffle ? 0 : 6)}" y2="${o.cy}" stroke="${pal.stroke}" stroke-width="0.9"/>`;
    // 4 folded channel slices on compact side
    for (let k = -1; k <= 1; k++) {
      g += `<line x1="${compX - dir * 10}" y1="${o.cy + k * 9}" x2="${compX}" y2="${o.cy + k * 9}" stroke="${pal.stroke}" stroke-width="0.8" opacity="0.65"/>`;
    }
    g += `<text x="${o.cx}" y="${o.cy - 2}" text-anchor="middle" fill="${pal.text}" font-size="7.8" font-weight="700" font-family="IBM Plex Mono, monospace">${unshuffle ? 'S2D' : 'PS2'}</text>`;
    g += `<text x="${o.cx}" y="${o.cy + 9}" text-anchor="middle" fill="${pal.stroke}" font-size="7.2" font-family="IBM Plex Mono, monospace">${unshuffle ? '2×2↓4c' : '4c→2×2↑'}</text>`;
    g += `<text x="${o.cx}" y="${o.cy - 45}" text-anchor="middle" fill="#0F172A" font-size="8.2" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.topLbl || '')}</text>`;
    g += `<text x="${o.cx}" y="${o.cy + 52}" text-anchor="middle" fill="${pal.text}" font-size="8" font-weight="700" font-family="IBM Plex Sans, sans-serif">${esc(o.botLbl || '')}</text>`;
    g += `<text x="${o.cx}" y="${o.cy + 63}" text-anchor="middle" fill="#64748B" font-size="7.3" font-family="IBM Plex Mono, monospace">${esc(o.botSub || '')}</text>`;
    g += `</g>`;
    return g;
  }

  /**
   * Attention Diamond / Multi-Head Fan-Out Glyph
   */
  function attnDiamond(o) {
    const pal = PAL.attn;
    const r = o.r || 24;
    let g = `<g class="arx-node" data-nid="${esc(o.id)}">`;
    g += `<polygon class="arx-shape" points="${o.cx},${o.cy - r} ${o.cx + r + 8},${o.cy} ${o.cx},${o.cy + r} ${o.cx - r - 8},${o.cy}" fill="${pal.fill}" stroke="${pal.stroke}" stroke-width="1.35" stroke-linejoin="round"/>`;
    // Mini multi-head fan rays inside top of diamond
    const heads = o.heads || 1;
    const fan = heads > 1 ? [-8, -2.7, 2.7, 8] : [-5, 0, 5];
    fan.forEach(dx => {
      g += `<line x1="${o.cx}" y1="${o.cy - r + 6}" x2="${o.cx + dx}" y2="${o.cy - 4}" stroke="${pal.stroke}" stroke-width="0.9" opacity="0.65"/>`;
    });
    g += `<text x="${o.cx}" y="${o.cy + 3.5}" text-anchor="middle" fill="${pal.text}" font-size="8.2" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.label)}</text>`;
    g += `<text x="${o.cx}" y="${o.cy + 13}" text-anchor="middle" fill="${pal.stroke}" font-size="6.8" font-family="IBM Plex Mono, monospace">${esc(o.sub || 'EXP_LUT')}</text>`;
    if (o.caption) {
      g += `<text x="${o.cx}" y="${o.cy + r + 13}" text-anchor="middle" fill="${pal.text}" font-size="7.6" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.caption)}</text>`;
    }
    g += `</g>`;
    return g;
  }

  /**
   * Circular Operator Node (© Concat or ⊕ Residual Sum)
   */
  function opCircle(cx, cy, glyph, strokeColor) {
    return `<g>
      <circle cx="${cx}" cy="${cy}" r="8.5" fill="#FFFFFF" stroke="${strokeColor || '#334155'}" stroke-width="1.25"/>
      <text x="${cx}" y="${cy + 3.3}" text-anchor="middle" fill="${strokeColor || '#0F172A'}" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace">${glyph}</text>
    </g>`;
  }

  /**
   * Curved Dashed Skip-Connection Bridge spanning Encoder -> Decoder
   */
  function skipBridge(x1, y1, x2, y2, archY, label, uid) {
    const midX = (x1 + x2) / 2;
    let s = `<path d="M ${x1},${y1} C ${x1},${archY} ${x2},${archY} ${x2 - 11},${y2}" fill="none" stroke="#64748B" stroke-width="1.2" stroke-dasharray="4,3" marker-end="url(#arx-arr-skip-${uid})"/>`;
    if (label) {
      const ly = archY + (y1 - archY) * 0.25;
      s += `<rect x="${midX - 36}" y="${ly - 8}" width="72" height="13" rx="2" fill="#FFFFFF" opacity="0.92"/>`;
      s += `<text x="${midX}" y="${ly + 1.5}" text-anchor="middle" fill="#475569" font-size="7.4" font-family="IBM Plex Mono, monospace">${esc(label)}</text>`;
    }
    s += opCircle(x2, y2, '©', '#475569');
    return s;
  }

  /**
   * Top Conditioning Rail (t_emb / CFG / AdaGN / AdaLN-Single)
   */
  function condRail(o, uid) {
    let g = `<g class="arx-node" data-nid="${esc(o.id)}">`;
    // Source pill on left-top
    g += `<rect class="arx-shape" x="${o.pillX}" y="${o.y - 11}" width="${o.pillW}" height="22" rx="11" fill="${PAL.cond.fill}" stroke="${PAL.cond.stroke}" stroke-width="1.25"/>`;
    g += `<text x="${o.pillX + o.pillW / 2}" y="${o.y + 3}" text-anchor="middle" fill="${PAL.cond.text}" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.label)}</text>`;
    // Horizontal rail line starts cleanly at right edge of pill
    const rx1 = o.pillX + o.pillW;
    g += `<line x1="${rx1}" y1="${o.y}" x2="${o.railEndX}" y2="${o.y}" stroke="${PAL.cond.stroke}" stroke-width="1.25" stroke-dasharray="5,2.5"/>`;
    // Vertical drop arrows into stages (if x falls under pill, start at pill bottom edge)
    o.drops.forEach(d => {
      const underPill = d.x >= o.pillX && d.x <= rx1;
      const startY = underPill ? (o.y + 11) : o.y;
      g += `<circle cx="${d.x}" cy="${startY}" r="2.4" fill="${PAL.cond.stroke}"/>`;
      g += `<line x1="${d.x}" y1="${startY + 2.4}" x2="${d.x}" y2="${d.yEnd}" stroke="${PAL.cond.stroke}" stroke-width="1.15" marker-end="url(#arx-arr-cond-${uid})"/>`;
    });
    g += `</g>`;
    return g;
  }

  /**
   * Color-Coded Precision Legend (top-right of every artboard)
   */
  function precisionLegend(items) {
    const colW = 88;
    const startX = 968 - items.length * colW;
    let s = `<g>`;
    items.forEach((it, idx) => {
      const pal = PAL[it.pal];
      const lx = startX + idx * colW;
      s += `<rect x="${lx}" y="10" width="10" height="10" rx="1.5" fill="${pal.fill}" stroke="${pal.stroke}" stroke-width="1.15"/>`;
      s += `<text x="${lx + 14}" y="18.5" fill="#334155" font-size="7.8" font-weight="600" font-family="IBM Plex Mono, monospace">${esc(it.lbl)}</text>`;
    });
    s += `</g>`;
    return s;
  }

  /**
   * Zoomed-In Micro-Block Topology Inset Panel
   */
  function microBlockInset(o, uid) {
    let g = `<g class="arx-node" data-nid="${esc(o.id)}">`;
    g += `<rect class="arx-shape" x="${o.x}" y="${o.y}" width="${o.w}" height="${o.h}" rx="4" fill="#FAFBFC" stroke="#94A3B8" stroke-width="1.15" stroke-dasharray="4,2.5"/>`;
    g += `<rect x="${o.x + 8}" y="${o.y - 8}" width="${o.titleW || 175}" height="15" rx="2" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>`;
    g += `<text x="${o.x + 14}" y="${o.y + 2.5}" fill="#0F172A" font-size="7.8" font-weight="700" font-family="IBM Plex Mono, monospace">${esc(o.title)}</text>`;

    const n = o.steps.length;
    const resExtra = o.hasResidual ? 34 : 0;
    const padX = 16;
    const gap = 12;
    const stepW = Math.min(82, Math.floor((o.w - padX * 2 - resExtra - (n - 1) * gap) / n));
    const blocksW = n * stepW + (n - 1) * gap;
    const totalW = blocksW + resExtra;
    const sx = o.x + (o.w - totalW) / 2;
    const midY = o.y + o.h * 0.54;

    o.steps.forEach((st, i) => {
      const pal = PAL[st.pal || 'int8'];
      const bx = sx + i * (stepW + gap);
      g += `<rect x="${bx}" y="${midY - 14}" width="${stepW}" height="28" rx="3" fill="${pal.fill}" stroke="${pal.stroke}" stroke-width="1.1"/>`;
      g += `<text x="${bx + stepW / 2}" y="${midY - 1.5}" text-anchor="middle" fill="${pal.text}" font-size="7.7" font-weight="700" font-family="IBM Plex Sans, sans-serif">${esc(st.t)}</text>`;
      g += `<text x="${bx + stepW / 2}" y="${midY + 9}" text-anchor="middle" fill="${pal.stroke}" font-size="6.7" font-family="IBM Plex Mono, monospace">${esc(st.s)}</text>`;
      if (i < n - 1) {
        g += `<line x1="${bx + stepW}" y1="${midY}" x2="${bx + stepW + gap - 2}" y2="${midY}" stroke="#475569" stroke-width="1.1" marker-end="url(#arx-arr-${uid})"/>`;
      }
    });

    // Clean residual skip arc over all blocks into dedicated ⊕ circle on the right
    if (o.hasResidual) {
      const rx1 = sx - 8;
      const sumX = sx + blocksW + 22;
      const ryTop = o.y + 15;
      g += `<line x1="${sx + blocksW}" y1="${midY}" x2="${sumX - 10}" y2="${midY}" stroke="#475569" stroke-width="1.1" marker-end="url(#arx-arr-${uid})"/>`;
      g += `<path d="M ${rx1},${midY} L ${rx1},${ryTop} L ${sumX},${ryTop} L ${sumX},${midY - 10}" fill="none" stroke="#64748B" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arx-arr-skip-${uid})"/>`;
      g += opCircle(sumX, midY, '⊕', '#334155');
    }

    if (o.footnote) {
      g += `<text x="${o.x + o.w / 2}" y="${o.y + o.h - 7}" text-anchor="middle" fill="#64748B" font-size="7.2" font-family="IBM Plex Mono, monospace">${esc(o.footnote)}</text>`;
    }
    g += `</g>`;
    return g;
  }

  function arrow(x1, y1, x2, y2, uid, color, markerName) {
    const mk = markerName || `arx-arr-${uid}`;
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color || '#334155'}" stroke-width="1.3" marker-end="url(#${mk})"/>`;
  }

  function curveArrow(d, uid, color, dashed, markerName) {
    const mk = markerName || `arx-arr-${uid}`;
    return `<path d="${d}" fill="none" stroke="${color || '#334155'}" stroke-width="1.3"${dashed ? ' stroke-dasharray="4,3"' : ''} marker-end="url(#${mk})"/>`;
  }

  /* =========================================================================
   * THE 6 ARXIV ARCHITECTURE DEFINITIONS
   * ========================================================================= */
  const ARCH_FIGURES = {

    /* -----------------------------------------------------------------------
     * 1. v1 — 3-Level Tiny U-Net (118K INT8, 125 KB BIN, 450 KB RAM)
     * ----------------------------------------------------------------------- */
    v1: {
      fam: 'v1',
      figNum: 'FIG. 2A',
      title: 'v1 — 3-Level Tiny U-Net (32 → 16 → 8 Bottleneck)',
      summary: '118,368 params · 124.9 KB PERSIAN.BIN · ~450 KB RAM · 20-step DDIM · Q8.8 INT16 activations',
      nodes: {
        in:   { title: 'Input Static Noise (x_t)', shape: '32×32×3', prec: 'Q8.8 INT16', ops: 'Irwin-Hall n=12 xorshift32 Gaussian PRNG (+6 bias fix, 0 floats)', buf: 'buf_x (6 KB)' },
        e1:   { title: 'Encoder Level 1 (32×32)', shape: '3 → 16 → 16', prec: 'INT8 weights · Q8.8', ops: '2× Conv3×3 + Folded BN (0 runtime ops) + t_emb + ReLU6 [0, 1536]', buf: 'buf_s1 (32 KB skip)' },
        p1:   { title: 'Downsample 1 (AvgPool 2×2)', shape: '32×32×16 → 16×16×16', prec: 'Q8.8 INT16', ops: 'Exact integer (a+b+c+d+2) >> 2 average pooling', buf: 'buf_a ↔ buf_b' },
        e2:   { title: 'Encoder Level 2 (16×16)', shape: '16 → 32 → 32', prec: 'INT8 weights · Q8.8', ops: '2× Conv3×3 + Folded BN + t_emb + ReLU6', buf: 'buf_s2 (16 KB skip)' },
        p2:   { title: 'Downsample 2 (AvgPool 2×2)', shape: '16×16×32 → 8×8×32', prec: 'Q8.8 INT16', ops: 'Exact integer 2×2 average pooling', buf: 'buf_a ↔ buf_b' },
        bot:  { title: 'Bottleneck (8×8 — Local RF Limit)', shape: '32 → 64 → 64', prec: 'INT8 weights · Q8.8', ops: '2× Conv3×3 + t_emb + ReLU6 (8×8 lacks full 32×32 global RF → blurry blobs)', buf: 'buf_a / buf_b (8 KB)' },
        u2:   { title: 'Upsample 2 (Nearest 2×)', shape: '8×8×64 → 16×16×64', prec: 'Q8.8 INT16', ops: 'Nearest-neighbor 2× pixel duplication + Concat buf_s2 (64+32=96ch)', buf: 'buf_a / buf_b' },
        d2:   { title: 'Decoder Level 2 (16×16)', shape: '96 → 32 → 32', prec: 'INT8 weights · Q8.8', ops: '2× Conv3×3 + Folded BN + t_emb + ReLU6', buf: 'buf_a / buf_b' },
        u1:   { title: 'Upsample 1 (Nearest 2×)', shape: '16×16×32 → 32×32×32', prec: 'Q8.8 INT16', ops: 'Nearest-neighbor 2× duplication + Concat buf_s1 (32+16=48ch)', buf: 'buf_a / buf_b' },
        d1:   { title: 'Decoder Level 1 + Out Conv', shape: '48 → 16 → 3', prec: 'INT8 weights · Q8.8', ops: 'Conv3×3 + ReLU6 + Linear OutConv3×3 → ε_θ(x_t, t) → 20-step DDIM', buf: 'buf_eps (6 KB)' },
        cond: { title: 'Precomputed Step-Bias Rail', shape: '[20 steps × C_out]', prec: 'Q8.8 INT16 LUT', ops: 'Sinusoidal MLP baked offline into per-step channel biases (0 runtime MLP)', buf: 'PERSIAN.BIN ROM' },
        blk:  { title: 'v1 Micro-Block Topology', shape: 'C_in → C_out (3×3)', prec: 'INT8 × Q8.8 → INT32', ops: 'IMUL accumulate → SAR 16 per-channel Q16.16 scale → + t_emb → ReLU6', buf: 'In-place buf_a/b' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="420" fill="#FFFFFF"/>`;
        s += `<text x="18" y="21" fill="#0F172A" font-size="10.5" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2A · v1 3-LEVEL TINY U-NET (118K PARAMS · 125 KB BIN)</text>`;
        s += precisionLegend([
          { pal: 'int16', lbl: 'Q8.8 I/O' },
          { pal: 'int8', lbl: 'INT8 Conv' },
          { pal: 'cond', lbl: 't_emb LUT' }
        ]);

        // Conditioning rail
        s += condRail({
          id: 'cond', pillX: 24, pillW: 162, y: 52, railEndX: 805,
          label: 't_emb[step] (baked LUT)',
          drops: [{ x: 196, yEnd: 100 }, { x: 342, yEnd: 158 }, { x: 492, yEnd: 208 }, { x: 642, yEnd: 158 }, { x: 786, yEnd: 100 }]
        }, uid);

        // Input
        s += isoSlab({ id: 'in', cx: 64, cy: 162, w: 14, h: 86, pal: 'int16', topLbl: '32×32', botLbl: 'Noise x_t', botSub: '3ch · Q8.8' });
        s += arrow(84, 162, 164, 162, uid);

        // Enc 1
        s += isoSlab({ id: 'e1', cx: 194, cy: 162, w: 22, h: 86, pal: 'int8', topLbl: '32×32', botLbl: 'Enc 1', botSub: '3→16ch' });
        // Pool 1
        s += arrow(216, 168, 242, 184, uid);
        s += trapezoidOp({ id: 'p1', cx: 266, cy: 196, w: 34, hLeft: 66, hRight: 44, pal: 'int8', glyph: '↓2×', sub: 'AvgPool' });
        s += arrow(285, 200, 314, 210, uid);

        // Enc 2
        s += isoSlab({ id: 'e2', cx: 342, cy: 214, w: 28, h: 64, pal: 'int8', topLbl: '16×16', botLbl: 'Enc 2', botSub: '16→32ch' });
        // Pool 2
        s += arrow(368, 222, 392, 236, uid);
        s += trapezoidOp({ id: 'p2', cx: 416, cy: 248, w: 34, hLeft: 48, hRight: 32, pal: 'int8', glyph: '↓2×', sub: 'AvgPool' });
        s += arrow(435, 252, 460, 258, uid);

        // Bottleneck 8x8
        s += isoSlab({ id: 'bot', cx: 492, cy: 262, w: 38, h: 46, pal: 'int8', topLbl: '8×8', botLbl: 'Bottleneck', botSub: '32→64ch' });

        // Up 2
        s += arrow(524, 258, 548, 250, uid);
        s += trapezoidOp({ id: 'u2', cx: 570, cy: 248, w: 34, hLeft: 32, hRight: 48, pal: 'int8', glyph: '↑2×', sub: 'Nearest' });
        s += arrow(589, 238, 616, 224, uid);

        // Dec 2
        s += isoSlab({ id: 'd2', cx: 642, cy: 214, w: 28, h: 64, pal: 'int8', topLbl: '16×16', botLbl: 'Dec 2', botSub: '96→32ch' });

        // Up 1
        s += arrow(668, 206, 694, 198, uid);
        s += trapezoidOp({ id: 'u1', cx: 718, cy: 196, w: 34, hLeft: 44, hRight: 66, pal: 'int8', glyph: '↑2×', sub: 'Nearest' });
        s += arrow(737, 186, 762, 172, uid);

        // Dec 1 + Out
        s += isoSlab({ id: 'd1', cx: 788, cy: 162, w: 22, h: 86, pal: 'int8', topLbl: '32×32', botLbl: 'Dec 1 + Out', botSub: '48→16→3' });
        s += arrow(810, 162, 882, 162, uid);
        s += isoSlab({ id: 'd1', cx: 906, cy: 162, w: 14, h: 86, pal: 'int16', topLbl: '32×32', botLbl: 'ε_θ Output', botSub: '20-step DDIM' });

        // Skip Bridges
        s += skipBridge(210, 134, 770, 134, 86, 'buf_s1 (16ch)', uid);
        s += skipBridge(360, 196, 622, 196, 152, 'buf_s2 (32ch)', uid);

        // Micro-block inset
        s += microBlockInset({
          id: 'blk', x: 26, y: 318, w: 510, h: 86,
          title: 'ZOOM: v1 CONV BLOCK (0 RUNTIME BN)', titleW: 218,
          steps: [
            { t: 'Conv 3×3', s: 'INT8×Q8.8', pal: 'int8' },
            { t: 'Folded BN', s: '0 ops (baked)', pal: 'int8' },
            { t: '+ t_emb[t]', s: 'Q8.8 bias', pal: 'cond' },
            { t: 'ReLU6', s: '[0, 1536]', pal: 'int16' }
          ],
          footnote: '11 Conv3×3 layers · Per-channel Q16.16 scale via IMUL + SAR 16 · Zero FPU'
        }, uid);

        // Architecture note box
        s += `<rect x="560" y="318" width="396" height="86" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>`;
        s += `<text x="576" y="338" fill="#0F172A" font-size="8.6" font-weight="700" font-family="IBM Plex Mono, monospace">BOTTLENECK LESSON (WHY v1 IS BLURRY)</text>`;
        s += `<text x="576" y="355" fill="#334155" font-size="8.2" font-family="IBM Plex Sans, sans-serif">• 8×8 bottleneck only sees local fur patches — cannot align left &amp; right eyes.</text>`;
        s += `<text x="576" y="371" fill="#334155" font-size="8.2" font-family="IBM Plex Sans, sans-serif">• Proved pure-integer 80386 diffusion works with zero quantization collapse.</text>`;
        s += `<text x="576" y="387" fill="#64748B" font-size="7.8" font-family="IBM Plex Mono, monospace">• FID: 535.1 · ViT P(Persian): 3.1% · Footprint: 450 KB / 8,192 KB</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 2. v2–v5 — 4-Level U-Net (841K INT8, 4×4 Global Bottleneck)
     * ----------------------------------------------------------------------- */
    v2: {
      fam: 'v2',
      figNum: 'FIG. 2B',
      title: 'v2–v5 — 4-Level U-Net (32 → 16 → 8 → 4 Global Bottleneck)',
      summary: '841,475 params · 816.6 KB PERSIAN.BIN · ~1.20 MB RAM · 30-step DDIM · Full 32×32 Global RF',
      nodes: {
        in:   { title: 'Input x_t (32×32×3)', shape: '32×32×3', prec: 'Q8.8 INT16', ops: 'Irwin-Hall Gaussian PRNG (30-step DDIM schedule)', buf: 'buf_x (6 KB)' },
        e1:   { title: 'Encoder 1 (32×32)', shape: '3 → 24 → 24', prec: 'INT8 · Q8.8', ops: '2× Conv3×3 + Folded BN + t_emb + ReLU6 (15 layers total)', buf: 'buf_s1 (48 KB)' },
        e2:   { title: 'Encoder 2 (16×16)', shape: '24 → 48 → 48', prec: 'INT8 · Q8.8', ops: 'AvgPool 2×2 + 2× Conv3×3 + Folded BN + ReLU6', buf: 'buf_s2 (24 KB)' },
        e3:   { title: 'Encoder 3 (8×8)', shape: '48 → 96 → 96', prec: 'INT8 · Q8.8', ops: 'AvgPool 2×2 + 2× Conv3×3 + Folded BN + ReLU6', buf: 'buf_s3 (12 KB)' },
        bot:  { title: 'Bottleneck (4×4 Global RF)', shape: '96 → 128 → 128', prec: 'INT8 · Q8.8', ops: '2× Conv3×3 at 4×4 spans entire 32×32 face → coherent eyes, ears, flat nose!', buf: 'buf_a / buf_b (4 KB)' },
        d3:   { title: 'Decoder 3 (8×8)', shape: '(128+96=224) → 96 → 96', prec: 'INT8 · Q8.8', ops: 'Nearest 2× + Concat buf_s3 + 2× Conv3×3 + ReLU6', buf: 'buf_a / buf_b' },
        d2:   { title: 'Decoder 2 (16×16)', shape: '(96+48=144) → 48 → 48', prec: 'INT8 · Q8.8', ops: 'Nearest 2× + Concat buf_s2 + 2× Conv3×3 + ReLU6', buf: 'buf_a / buf_b' },
        d1:   { title: 'Decoder 1 + Out Conv (32×32)', shape: '(48+24=72) → 24 → 3', prec: 'INT8 · Q8.8', ops: 'Nearest 2× + Concat buf_s1 + Conv3×3 + Linear OutConv', buf: 'buf_eps (6 KB)' },
        cond: { title: 'Precomputed Step-Bias Rail (30 steps)', shape: '[30 × C_out]', prec: 'Q8.8 INT16 LUT', ops: 'Baked offline sinusoidal time embedding + Min-SNR-5 (v3–v5) + EMA BN recal', buf: 'PERSIAN.BIN ROM' },
        blk:  { title: 'v2–v5 Micro-Block + Training Upgrade', shape: '15 Conv3×3 layers', prec: 'INT8 × Q8.8', ops: 'Drop-in binary across v2→v5; v5 fixes low-t starvation + 2-stage cat pretrain', buf: 'Static ~384 KB pool' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="420" fill="#FFFFFF"/>`;
        s += `<text x="18" y="21" fill="#0F172A" font-size="10.5" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2B · v2–v5 4-LEVEL U-NET (841K PARAMS · 4×4 GLOBAL BOTTLENECK)</text>`;
        s += precisionLegend([
          { pal: 'int16', lbl: 'Q8.8 I/O' },
          { pal: 'int8', lbl: 'INT8 Conv' },
          { pal: 'cond', lbl: 't_emb LUT' }
        ]);

        s += condRail({
          id: 'cond', pillX: 20, pillW: 162, y: 50, railEndX: 836,
          label: 't_emb[0..29] (30-step)',
          drops: [{ x: 152, yEnd: 88 }, { x: 266, yEnd: 138 }, { x: 378, yEnd: 184 }, { x: 492, yEnd: 224 }, { x: 606, yEnd: 184 }, { x: 718, yEnd: 138 }, { x: 832, yEnd: 88 }]
        }, uid);

        // Input
        s += isoSlab({ id: 'in', cx: 52, cy: 146, w: 12, h: 86, pal: 'int16', topLbl: '32×32', botLbl: 'x_t', botSub: '3ch' });
        s += arrow(70, 146, 128, 146, uid);

        // 4-Level Hourglass Encoder
        s += isoSlab({ id: 'e1', cx: 152, cy: 146, w: 22, h: 86, pal: 'int8', topLbl: '32×32', botLbl: 'Enc 1', botSub: '24ch' });
        s += trapezoidOp({ id: 'e2', cx: 208, cy: 174, w: 28, hLeft: 62, hRight: 44, pal: 'int8', glyph: '↓2' });
        s += isoSlab({ id: 'e2', cx: 266, cy: 188, w: 26, h: 64, pal: 'int8', topLbl: '16×16', botLbl: 'Enc 2', botSub: '48ch' });
        s += trapezoidOp({ id: 'e3', cx: 322, cy: 214, w: 28, hLeft: 44, hRight: 30, pal: 'int8', glyph: '↓2' });
        s += isoSlab({ id: 'e3', cx: 378, cy: 228, w: 32, h: 48, pal: 'int8', topLbl: '8×8', botLbl: 'Enc 3', botSub: '96ch' });
        s += trapezoidOp({ id: 'bot', cx: 434, cy: 252, w: 26, hLeft: 32, hRight: 22, pal: 'int8', glyph: '↓2' });

        // 4x4 Bottleneck
        s += isoSlab({ id: 'bot', cx: 492, cy: 264, w: 40, h: 34, pal: 'int8', topLbl: '4×4', botLbl: 'Bottleneck', botSub: '128ch · Global RF', badge: '4×4' });

        // 4-Level Hourglass Decoder
        s += trapezoidOp({ id: 'd3', cx: 550, cy: 252, w: 26, hLeft: 22, hRight: 32, pal: 'int8', glyph: '↑2' });
        s += isoSlab({ id: 'd3', cx: 606, cy: 228, w: 32, h: 48, pal: 'int8', topLbl: '8×8', botLbl: 'Dec 3', botSub: '224→96ch' });
        s += trapezoidOp({ id: 'd2', cx: 662, cy: 214, w: 28, hLeft: 30, hRight: 44, pal: 'int8', glyph: '↑2' });
        s += isoSlab({ id: 'd2', cx: 718, cy: 188, w: 26, h: 64, pal: 'int8', topLbl: '16×16', botLbl: 'Dec 2', botSub: '144→48ch' });
        s += trapezoidOp({ id: 'd1', cx: 774, cy: 174, w: 28, hLeft: 44, hRight: 62, pal: 'int8', glyph: '↑2' });
        s += isoSlab({ id: 'd1', cx: 832, cy: 146, w: 22, h: 86, pal: 'int8', topLbl: '32×32', botLbl: 'Dec 1+Out', botSub: '72→24→3' });

        s += arrow(854, 146, 906, 146, uid);
        s += isoSlab({ id: 'd1', cx: 928, cy: 146, w: 12, h: 86, pal: 'int16', topLbl: '32×32', botLbl: 'ε_θ', botSub: '30 DDIM' });

        // 3 Stacked Horizontal Skip Bridges
        s += skipBridge(170, 122, 814, 122, 76, 'buf_s1 (24ch)', uid);
        s += skipBridge(284, 170, 698, 170, 128, 'buf_s2 (48ch)', uid);
        s += skipBridge(400, 214, 584, 214, 180, 'buf_s3 (96ch)', uid);

        // Micro-block inset
        s += microBlockInset({
          id: 'blk', x: 24, y: 322, w: 516, h: 84,
          title: 'ZOOM: 15-LAYER DROP-IN U-NET BLOCK (v2 → v5)', titleW: 258,
          steps: [
            { t: 'Conv 3×3', s: 'INT8×Q8.8', pal: 'int8' },
            { t: 'Folded BN', s: 'EMA recal', pal: 'int8' },
            { t: '+ t_emb', s: '30-step LUT', pal: 'cond' },
            { t: 'ReLU6', s: '[0, 1536]', pal: 'int16' }
          ],
          footnote: 'Exact same 816.6 KB binary schema from v2 to v5 · v5 FID 427.4 / Sim 72.3%'
        }, uid);

        s += `<rect x="562" y="322" width="394" height="84" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>`;
        s += `<text x="578" y="341" fill="#0F172A" font-size="8.6" font-weight="700" font-family="IBM Plex Mono, monospace">WHAT CHANGED INSIDE SAME 817 KB WEIGHTS</text>`;
        s += `<text x="578" y="357" fill="#334155" font-size="8.1" font-family="IBM Plex Sans, sans-serif">• v2→v3: Tightly aligned Oxford Persian face crops + Min-SNR-5.</text>`;
        s += `<text x="578" y="372" fill="#334155" font-size="8.1" font-family="IBM Plex Sans, sans-serif">• v4: 2-stage pretrain (1,181 multi-breed cat faces → Persian fine-tune).</text>`;
        s += `<text x="578" y="387" fill="#334155" font-size="8.1" font-family="IBM Plex Sans, sans-serif">• v5: Clamped low-t floor (0.35) + EMA BN recalibration → smooth fur.</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 3. v6–v11 — Residual U-Net + CFG + 4×4 Self-Attention (1.6M–2.8M INT8)
     * ----------------------------------------------------------------------- */
    v6: {
      fam: 'v6',
      figNum: 'FIG. 2C',
      title: 'v6–v11 — Residual U-Net + Pure-Integer CFG + 4×4 Self-Attention',
      summary: '1.59M–2.83M params · 1.59–2.81 MB BIN (v2, flags=3) · ~3.57 MB RAM · 32×32 Peak Sim 83.9%',
      nodes: {
        in:   { title: 'Input x_t + 2× CFG Pass', shape: '32×32×3 (Cond + Uncond)', prec: 'Q8.8 INT16', ops: 'Runs U-Net twice per step: unconditional (c=0) & Persian (c=1) using static buf_eps_u', buf: 'buf_x, buf_eps_u (12 KB)' },
        e1:   { title: 'Residual Enc 1 (32×32)', shape: '3 → 48 → 48 (v8–v11)', prec: 'INT8 QAT · Q8.8', ops: 'Conv3×3 + Residual Skip (⊕) on all 7 _b blocks · AFHQv2 + Oxford trained', buf: 'buf_s1 (96 KB)' },
        e2:   { title: 'Residual Enc 2 (16×16)', shape: '48 → 96 → 96', prec: 'INT8 QAT · Q8.8', ops: 'AvgPool 2×2 + 2× Conv3×3 + Residual Skip', buf: 'buf_s2 (48 KB)' },
        e3:   { title: 'Residual Enc 3 (8×8)', shape: '96 → 160 → 160', prec: 'INT8 QAT · Q8.8', ops: 'AvgPool 2×2 + 2× Conv3×3 + Residual Skip', buf: 'buf_s3 (20 KB)' },
        bot:  { title: 'Bottleneck Conv (4×4)', shape: '160 → 256 → 256', prec: 'INT8 QAT · Q8.8', ops: '2× Conv3×3 + Residual Skip at 4×4 spatial resolution', buf: 'buf_a / buf_b' },
        attn: { title: '4×4 Pure-Integer Self-Attention (v10–v11)', shape: '16 tokens · 256 ↔ d=64', prec: 'INT8 · EXP_LUT', ops: '1×1 Q/K/V/O projections · exact >>3 (1/√64) scale · 256-entry EXP_LUT softmax · zero-init O-proj (+67.5 KB)', buf: 'q/k/v_buf (4 KB)' },
        d3:   { title: 'Residual Dec 3 (8×8)', shape: '(256+160) → 160', prec: 'INT8 QAT · Q8.8', ops: 'Nearest 2× + Concat buf_s3 + Residual Conv block', buf: 'buf_a / buf_b' },
        d2:   { title: 'Residual Dec 2 (16×16)', shape: '(160+96) → 96', prec: 'INT8 QAT · Q8.8', ops: 'Nearest 2× + Concat buf_s2 + Residual Conv block', buf: 'buf_a / buf_b' },
        d1:   { title: 'Residual Dec 1 + CFG Mix', shape: '(96+48) → 48 → 3', prec: 'INT8 · Q8.8 CFG', ops: 'Linear OutConv → Pure-integer CFG: ε = ε_u + ((w_q8 · (ε_c − ε_u)) >> 8), w=2.0–2.5', buf: 'buf_eps, buf_eps_u' },
        cond: { title: 'Time + Class Conditioning Rail (CFG)', shape: '[steps × 2 classes × C]', prec: 'Q8.8 INT16 LUT', ops: 'Separate baked bias tables for c=0 (uncond cat) and c=1 (studio Persian)', buf: 'PERSIAN.BIN v2' },
        blk:  { title: 'v6–v11 Residual Block (flags & 1)', shape: 'Conv_a → Conv_b ⊕', prec: 'STE INT8 + Q8.8 QAT', ops: 'Every _b conv adds skip from _a output before ReLU6 — unlocked 2.8M capacity', buf: 'buf_a ↔ buf_b' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="420" fill="#FFFFFF"/>`;
        s += `<text x="18" y="21" fill="#0F172A" font-size="10.5" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2C · v6–v11 RESIDUAL U-NET + CFG + 4×4 SELF-ATTENTION (2.83M INT8)</text>`;
        s += precisionLegend([
          { pal: 'int16', lbl: 'Q8.8 I/O' },
          { pal: 'int8', lbl: 'INT8 ResConv' },
          { pal: 'attn', lbl: '4×4 Attn' },
          { pal: 'cond', lbl: 't+class CFG' }
        ]);

        s += condRail({
          id: 'cond', pillX: 18, pillW: 182, y: 50, railEndX: 800,
          label: 't_emb + class ∈ {0,1} (CFG)',
          drops: [{ x: 146, yEnd: 88 }, { x: 254, yEnd: 136 }, { x: 356, yEnd: 180 }, { x: 446, yEnd: 222 }, { x: 594, yEnd: 180 }, { x: 696, yEnd: 136 }, { x: 798, yEnd: 88 }]
        }, uid);

        // Input
        s += isoSlab({ id: 'in', cx: 50, cy: 144, w: 14, h: 86, pal: 'int16', topLbl: '32×32', botLbl: 'x_t (2×)', botSub: 'c=0, c=1' });
        s += arrow(70, 144, 120, 144, uid);

        // Encoders
        s += isoSlab({ id: 'e1', cx: 146, cy: 144, w: 24, h: 86, pal: 'int8', topLbl: '32×32', botLbl: 'Enc 1', botSub: '48ch · Res', badge: '⊕' });
        s += trapezoidOp({ id: 'e2', cx: 200, cy: 170, w: 24, hLeft: 62, hRight: 44, pal: 'int8', glyph: '↓2' });
        s += isoSlab({ id: 'e2', cx: 254, cy: 184, w: 28, h: 64, pal: 'int8', topLbl: '16×16', botLbl: 'Enc 2', botSub: '96ch · Res', badge: '⊕' });
        s += trapezoidOp({ id: 'e3', cx: 306, cy: 208, w: 24, hLeft: 44, hRight: 30, pal: 'int8', glyph: '↓2' });
        s += isoSlab({ id: 'e3', cx: 356, cy: 222, w: 34, h: 48, pal: 'int8', topLbl: '8×8', botLbl: 'Enc 3', botSub: '160ch · Res', badge: '⊕' });
        s += trapezoidOp({ id: 'bot', cx: 404, cy: 246, w: 22, hLeft: 32, hRight: 22, pal: 'int8', glyph: '↓2' });

        // Valley floor: Bottleneck 4x4 + 4x4 Self-Attention Diamond!
        s += isoSlab({ id: 'bot', cx: 446, cy: 258, w: 36, h: 34, pal: 'int8', topLbl: '4×4', botLbl: 'Bot', botSub: '256ch' });
        s += arrow(472, 258, 488, 258, uid);
        s += attnDiamond({ id: 'attn', cx: 522, cy: 258, r: 24, heads: 1, label: '4×4 MHSA', sub: '16t · d=64', caption: 'EXP_LUT (>>3)' });

        // Decoders
        s += trapezoidOp({ id: 'd3', cx: 562, cy: 246, w: 22, hLeft: 22, hRight: 32, pal: 'int8', glyph: '↑2' });
        s += isoSlab({ id: 'd3', cx: 604, cy: 222, w: 34, h: 48, pal: 'int8', topLbl: '8×8', botLbl: 'Dec 3', botSub: '160ch · Res', badge: '⊕' });
        s += trapezoidOp({ id: 'd2', cx: 652, cy: 208, w: 24, hLeft: 30, hRight: 44, pal: 'int8', glyph: '↑2' });
        s += isoSlab({ id: 'd2', cx: 700, cy: 184, w: 28, h: 64, pal: 'int8', topLbl: '16×16', botLbl: 'Dec 2', botSub: '96ch · Res', badge: '⊕' });
        s += trapezoidOp({ id: 'd1', cx: 750, cy: 170, w: 24, hLeft: 44, hRight: 62, pal: 'int8', glyph: '↑2' });
        s += isoSlab({ id: 'd1', cx: 800, cy: 144, w: 24, h: 86, pal: 'int8', topLbl: '32×32', botLbl: 'Dec 1+Out', botSub: '48→3ch', badge: '⊕' });

        // CFG Mixer Box on Right
        s += arrow(824, 144, 852, 144, uid);
        s += `<g class="arx-node" data-nid="d1">`;
        s += `<rect class="arx-shape" x="856" y="106" width="106" height="76" rx="4" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.3"/>`;
        s += `<text x="909" y="128" text-anchor="middle" fill="#1E3A8A" font-size="9" font-weight="700" font-family="IBM Plex Sans, sans-serif">Integer CFG</text>`;
        s += `<text x="909" y="144" text-anchor="middle" fill="#1D4ED8" font-size="8" font-family="IBM Plex Mono, monospace">ε_u + w(ε_c−ε_u)</text>`;
        s += `<text x="909" y="158" text-anchor="middle" fill="#3B82F6" font-size="7.5" font-family="IBM Plex Mono, monospace">w = 2.0..2.5 (q8)</text>`;
        s += `<text x="909" y="172" text-anchor="middle" fill="#475569" font-size="7.3" font-family="IBM Plex Mono, monospace">30-step DDIM</text>`;
        s += `</g>`;

        // Skip Bridges
        s += skipBridge(166, 120, 780, 120, 74, 'buf_s1 (48ch)', uid);
        s += skipBridge(274, 166, 680, 166, 124, 'buf_s2 (96ch)', uid);
        s += skipBridge(380, 208, 582, 208, 174, 'buf_s3 (160ch)', uid);

        // Micro-block inset
        s += microBlockInset({
          id: 'blk', x: 24, y: 318, w: 530, h: 88, hasResidual: true,
          title: 'ZOOM: RESIDUAL BLOCK + STE Q8.8 QAT', titleW: 230,
          steps: [
            { t: 'Conv_a 3×3', s: 'INT8 + BN', pal: 'int8' },
            { t: 'ReLU6', s: 'Q8.8 [0,6]', pal: 'int16' },
            { t: 'Conv_b 3×3', s: 'INT8 + t_emb', pal: 'int8' },
            { t: '⊕ + ReLU6', s: 'Residual skip', pal: 'int16' }
          ],
          footnote: 'v10 added 4×4 Q·Kᵀ/√64 (>>3) + 256-entry EXP_LUT softmax → symmetrical eyes & ears'
        }, uid);

        // Attention math card
        s += `<rect x="574" y="318" width="386" height="88" rx="4" fill="#F5F3FF" stroke="#C4B5FD" stroke-width="1.15"/>`;
        s += `<text x="590" y="338" fill="#4C1D95" font-size="8.6" font-weight="700" font-family="IBM Plex Mono, monospace">4×4 PURE-INTEGER SOFTMAX (0 FLOPS)</text>`;
        s += `<text x="590" y="355" fill="#334155" font-size="8" font-family="IBM Plex Mono, monospace">s_ij = ((Q_i · K_j) >> 11)   # exact 1/√64 = >>3</text>`;
        s += `<text x="590" y="370" fill="#334155" font-size="8" font-family="IBM Plex Mono, monospace">w_ij = EXP_LUT[clamp(s_max - s_ij, 0, 255)]</text>`;
        s += `<text x="590" y="385" fill="#334155" font-size="8" font-family="IBM Plex Mono, monospace">out  = (Σ_j w_ij · V_j + sum/2) / sum  # 1 div/tok</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 4. v12–v19 — 8 MB 64→352 Q4.11 U-Net + 4×4 & 8×8 Attn + ESRGAN386-64
     * ----------------------------------------------------------------------- */
    v12: {
      fam: 'v12',
      figNum: 'FIG. 2D',
      title: 'v12–v19 — 8 MB Q4.11 U-Net + 4×4 & 8×8 Attn + ESRGAN386-64 Tail',
      summary: '5.62M params · 5.66 MB BIN (flags=91) · ~6.99 MB RAM · 50-step DDIM · PixelShuffle 2× to 64×64',
      nodes: {
        in:    { title: '32×32 Input (Q4.11 High-Precision)', shape: '32×32×3', prec: 'Q4.11 INT16 (Q_ONE=2048)', ops: '8× finer fixed-point activation grid than Q8.8 (v16+), 50-step DDIM + CFG w=2.5', buf: 'buf_x (6 KB)' },
        enc:   { title: '8 MB Wide Encoder (64 → 128 → 224)', shape: '32²×64 → 16²×128 → 8²×224', prec: 'INT8 QAT · Q4.11', ops: '3-level residual Conv3×3 + AvgPool 2×2 + Folded BN + Q4.11 ReLU6 [0, 12288]', buf: 'buf_s1(128K), s2(64K), s3(28K)' },
        attn4: { title: '4×4 Bottleneck Self-Attention', shape: '352ch (16 tokens, d=64)', prec: 'INT8 · EXP_LUT', ops: '352ch bottleneck conv + 4×4 global self-attention via 256-entry EXP_LUT', buf: 'buf_a / attn_scratch' },
        attn8: { title: '8×8 Decoder Self-Attention (v17+)', shape: '224ch (64 tokens, d=64)', prec: 'INT8 · EXP_LUT', ops: 'Inserted after Dec 3_b (flags & 16, +57 KB) — aligns whiskers, eyes, ear tips globally', buf: 'attn_scratch (16 KB)' },
        dec:   { title: 'Wide Residual Decoder (224 → 128 → 64 → 3)', shape: '8² → 16² → 32²×3', prec: 'INT8 QAT · Q4.11', ops: 'Nearest 2× + Skip Concat + Residual Conv3×3 + CFG mix → clean 32×32 cat', buf: 'buf_a / buf_b (512 KB)' },
        esr:   { title: 'ESRGAN386-64 Trunk (v19, BN-Free)', shape: '32×32×64 (5× Scaled-Res)', prec: 'INT8 QAT · Q4.11', ops: '5× BN-free residual blocks scaled by >>2 (×0.25) trained with VGG19 + RaGAN PatchD + FFT HF', buf: 'buf_a / buf_b (reused!)' },
        ps2:   { title: 'PixelShuffle 2× Unfolding Prism', shape: '32×32×(4×C) → 64×64×C → 3', prec: 'INT8 · Q4.11', ops: 'Zero-staircase sub-pixel shuffle + 2 HR Conv3×3 + pure-integer Bilinear 2× skip (2×2 ratio 1.20→0.998!)', buf: 'buf_sr_in / buf_sr_x' },
        vga:   { title: 'VGA Mode 13h Adaptive DAC', shape: '64×64×3 → 256 6-bit RGB', prec: '6-bit DAC + 2×2 Bayer', ops: '8-level integer median-cut builds custom 256-color fur palette per cat → 0xA0000', buf: 'VGA VRAM (64 KB)' },
        blk:   { title: 'ESRGAN386-64 BN-Free Micro-Block', shape: '64ch → 64ch (×0.25 skip)', prec: 'INT8 × Q4.11', ops: 'Conv3×3 → ReLU6 → Conv3×3 → SAR 2 (>>2) → ⊕ Skip (zero BatchNorm artifacts)', buf: 'Zero extra RAM!' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="425" fill="#FFFFFF"/>`;
        s += `<text x="18" y="20" fill="#0F172A" font-size="9.6" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2D · v12–v19 8 MB Q4.11 U-NET + 4×4/8×8 ATTN + ESRGAN386-64</text>`;
        s += precisionLegend([
          { pal: 'int16', lbl: 'Q4.11 I/O' },
          { pal: 'int8', lbl: 'INT8 U-Net' },
          { pal: 'attn', lbl: '4×4 & 8×8 Attn' },
          { pal: 'gan', lbl: 'ESRGAN-64' },
          { pal: 'vga', lbl: 'VGA DAC' }
        ]);

        // Stage dividers (Stage 1: 32x32 Diffusion | Stage 2: 64x64 ESRGAN)
        s += `<rect x="16" y="34" width="538" height="266" rx="4" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,3"/>`;
        s += `<text x="26" y="49" fill="#334155" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">STAGE 1 · 50-STEP DDIM + CFG U-NET (32×32 · 5.35M PARAMS)</text>`;

        s += `<rect x="568" y="34" width="396" height="266" rx="4" fill="#F5FDF9" stroke="#6EE7B7" stroke-width="1.15" stroke-dasharray="4,3"/>`;
        s += `<text x="578" y="49" fill="#047857" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">STAGE 2 · BN-FREE ESRGAN386-64 (32→64 · 270K)</text>`;

        // Stage 1: Compact 4-Level Hourglass with 4x4 + 8x8 Attention Diamonds
        s += isoSlab({ id: 'in', cx: 46, cy: 132, w: 12, h: 78, pal: 'int16', topLbl: '32²', botLbl: 'x_t', botSub: 'Q4.11' });
        s += arrow(63, 132, 86, 132, uid);

        s += isoSlab({ id: 'enc', cx: 108, cy: 132, w: 22, h: 78, pal: 'int8', topLbl: '32²', botLbl: 'E1', botSub: '64ch' });
        s += trapezoidOp({ id: 'enc', cx: 146, cy: 158, w: 20, hLeft: 54, hRight: 38, pal: 'int8', glyph: '↓' });
        s += isoSlab({ id: 'enc', cx: 180, cy: 172, w: 26, h: 56, pal: 'int8', topLbl: '16²', botLbl: 'E2', botSub: '128ch' });
        s += trapezoidOp({ id: 'enc', cx: 218, cy: 198, w: 20, hLeft: 38, hRight: 26, pal: 'int8', glyph: '↓' });
        s += isoSlab({ id: 'enc', cx: 252, cy: 210, w: 30, h: 42, pal: 'int8', topLbl: '8²', botLbl: 'E3', botSub: '224ch' });

        // 4x4 Bottleneck + 4x4 Attn Diamond
        s += arrow(274, 224, 290, 240, uid);
        s += attnDiamond({ id: 'attn4', cx: 316, cy: 252, r: 22, heads: 1, label: '4×4', sub: '352ch' });

        // Up to 8x8 Dec + 8x8 Attn Diamond!
        s += arrow(342, 242, 360, 226, uid);
        s += attnDiamond({ id: 'attn8', cx: 386, cy: 210, r: 21, heads: 1, label: '8×8', sub: '224ch' });

        // Up to 16x16 & 32x32 Dec
        s += trapezoidOp({ id: 'dec', cx: 424, cy: 194, w: 18, hLeft: 26, hRight: 38, pal: 'int8', glyph: '↑' });
        s += isoSlab({ id: 'dec', cx: 454, cy: 172, w: 24, h: 56, pal: 'int8', topLbl: '16²', botLbl: 'D2', botSub: '128ch' });
        s += trapezoidOp({ id: 'dec', cx: 488, cy: 154, w: 18, hLeft: 38, hRight: 54, pal: 'int8', glyph: '↑' });
        s += isoSlab({ id: 'dec', cx: 520, cy: 132, w: 22, h: 78, pal: 'int8', topLbl: '32²', botLbl: 'D1+CFG', botSub: '64→3' });

        // Skip Bridges
        s += skipBridge(126, 108, 502, 108, 66, 's1 (64ch)', uid);
        s += skipBridge(198, 156, 436, 156, 120, 's2 (128ch)', uid);
        s += skipBridge(272, 198, 362, 198, 174, 's3', uid);

        // Handoff arrow Stage 1 -> Stage 2
        s += arrow(542, 132, 586, 132, uid, '#047857', `arx-arr-gan-${uid}`);

        // Stage 2: ESRGAN386-64 (5x Scaled-Res @ 32x32 -> PixelShuffle 2x -> HR Conv + Bilinear Skip -> VGA)
        s += isoSlab({ id: 'esr', cx: 616, cy: 132, w: 34, h: 66, pal: 'gan', topLbl: '32×32', botLbl: '5× Res (>>2)', botSub: '64ch BN-free', badge: '5×' });
        s += arrow(645, 132, 676, 132, uid, '#047857', `arx-arr-gan-${uid}`);

        // PixelShuffle 2x Unfolding Prism
        s += foldPrism({ id: 'ps2', cx: 706, cy: 132, mode: 'shuffle', pal: 'gan', topLbl: '32²→64²', botLbl: 'PixelShuffle 2×', botSub: '4×C → 2×2 HR' });
        s += arrow(738, 132, 764, 132, uid, '#047857', `arx-arr-gan-${uid}`);

        // HR Refine Slab + Bilinear 2x Skip ⊕
        s += isoSlab({ id: 'ps2', cx: 790, cy: 132, w: 22, h: 92, pal: 'gan', topLbl: '64×64', botLbl: '2× HR Conv', botSub: '32→3ch' });

        // Curved Bilinear 2x Skip over ESRGAN trunk into ⊕!
        s += curveArrow('M 576,132 C 576,244 828,244 838,154', uid, '#047857', true, `arx-arr-gan-${uid}`);
        s += `<rect x="652" y="218" width="114" height="14" rx="2" fill="#FFFFFF" opacity="0.92"/>`;
        s += `<text x="709" y="228" text-anchor="middle" fill="#047857" font-size="7.5" font-weight="600" font-family="IBM Plex Mono, monospace">Bilinear 2× Int Skip</text>`;
        s += opCircle(838, 132, '⊕', '#047857');
        s += arrow(810, 132, 826, 132, uid, '#047857', `arx-arr-gan-${uid}`);
        s += arrow(847, 132, 882, 132, uid, '#BE123C');

        // VGA Mode 13h Output Card
        s += isoSlab({ id: 'vga', cx: 912, cy: 132, w: 22, h: 92, pal: 'vga', topLbl: '64×64', botLbl: 'VGA 13h', botSub: '256-DAC', badge: '6b' });

        // Micro-block inset
        s += microBlockInset({
          id: 'blk', x: 24, y: 318, w: 540, h: 90, hasResidual: true,
          title: 'ZOOM: ESRGAN386-64 SCALED-RES BLOCK (BN-FREE)', titleW: 280,
          steps: [
            { t: 'Conv 3×3', s: '64→64 INT8', pal: 'gan' },
            { t: 'ReLU6', s: 'Q4.11', pal: 'int16' },
            { t: 'Conv 3×3', s: '64→64 INT8', pal: 'gan' },
            { t: 'SAR 2 (>>2)', s: '×0.25 scale', pal: 'gan' }
          ],
          footnote: 'Trained with VGG19 + RaGAN PatchD + FFT HF · Reuses U-Net buf_a/b (0 extra RAM)'
        }, uid);

        s += `<rect x="582" y="318" width="382" height="90" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>`;
        s += `<text x="598" y="338" fill="#0F172A" font-size="8.6" font-weight="700" font-family="IBM Plex Mono, monospace">v19 BREAKTHROUGH METRICS (386 INT8)</text>`;
        s += `<text x="598" y="355" fill="#334155" font-size="8.1" font-family="IBM Plex Sans, sans-serif">• PixelShuffle + Bilinear skip crushed 2×2 staircasing: 1.202 → 0.998.</text>`;
        s += `<text x="598" y="371" fill="#334155" font-size="8.1" font-family="IBM Plex Sans, sans-serif">• Sharpness lap_var tripled: 0.0052 (v17) → 0.0132 (v19), FID 229.8.</text>`;
        s += `<text x="598" y="387" fill="#64748B" font-size="7.7" font-family="IBM Plex Mono, monospace">• Footprint: 5,659 KB BIN + 1,334 KB buffers = 6.99 MB / 8.00 MB</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 5. v20–v23 — Native 64×64 Space-to-Depth RF ADM-U-Net + NF4-blk36 (9.34M)
     * ----------------------------------------------------------------------- */
    v20: {
      fam: 'v20',
      figNum: 'FIG. 2E',
      title: 'v20–v23 — Native 64×64 Space-to-Depth RF ADM-U-Net + NF4-blk36 (9.34M)',
      summary: '9.34M params packed into 5.66 MB (4.22 bpp NF4-blk36) · ~6.65 MB RAM · 25-step Heun ODE · ViT P(Persian) 89.6%',
      nodes: {
        s2d:    { title: 'PixelUnshuffle 2×2 (Space-to-Depth)', shape: '64×64×3 → 32×32×12', prec: 'INT16 Boundary (fmt=1)', ops: 'Losslessly folds 64×64 RGB into 32×32×12 — native 64×64 generation at 32×32 compute cost!', buf: 'WorkV3.x (24 KB)' },
        e1:     { title: 'ADM Encoder 1 (32×32)', shape: '12 → 64 (2× ADM ResBlocks)', prec: 'NF4-blk36 (4.22 bpp)', ops: 'GroupNorm(isqrt64) + SiLU 513-LUT + NF4 Conv3×3 + AdaGN(1+γ,β) + unclamped skip', buf: 'WorkV3.s1 (128 KB)' },
        e2:     { title: 'ADM Encoder 2 (16×16)', shape: '64 → 128 (2× ADM ResBlocks)', prec: 'NF4-blk36 (4.22 bpp)', ops: 'AvgPool 2×2 + 2× NF4 ADM ResBlocks (on-the-fly nibble unpack to w_tmp)', buf: 'WorkV3.s2 (64 KB)' },
        e3:     { title: 'ADM Encoder 3 + 4H MHSA (8×8)', shape: '128 → 224 + 4H MHSA', prec: 'NF4-blk36 + INT8 Attn', ops: '2× ADM ResBlocks + 4-Head MHSA (d_attn=128 = 4×32, 64 tokens, single-div EXP_LUT)', buf: 'WorkV3.s3 (28 KB)' },
        bot:    { title: 'Bottleneck 4×4 + 4-Head MHSA', shape: '224 → 352 + 4H MHSA', prec: 'NF4-blk36 + INT8 Attn', ops: 'ResBlock → 4-Head MHSA (16 tokens, 4×32) → ResBlock; global symmetry & coat coherence', buf: 'WorkV3.pool (640 KB)' },
        d3:     { title: 'ADM Decoder 3 + 4H MHSA (8×8)', shape: '(352+224) → 224 + 4H MHSA', prec: 'NF4-blk36 + INT8 Attn', ops: 'Bilinear 2× ↑ (zero checkerboard!) + Concat s3 + 2× ADM ResBlocks + 4H MHSA', buf: 'WorkV3.pool' },
        d2:     { title: 'ADM Decoder 2 (16×16)', shape: '(224+128) → 128', prec: 'NF4-blk36 (4.22 bpp)', ops: 'Bilinear 2× ↑ + Concat s2 + 2× ADM ResBlocks with AdaGN modulation', buf: 'WorkV3.pool' },
        d1:     { title: 'ADM Decoder 1 + INT16 Out (32×32)', shape: '(128+64) → 64 → 12', prec: 'NF4 + INT16 Out (fmt=1)', ops: 'Bilinear 2× ↑ + Concat s1 + OutGN + SiLU + INT16 Conv3×3 → velocity v_θ(x_t, t)', buf: 'WorkV3.v1 / v2 (48 KB)' },
        ps2:    { title: 'Heun 2nd-Order RF ODE + PixelShuffle 2×2', shape: '32×32×12 → 64×64×3', prec: 'Q4.11 / INT16', ops: '25-step Rectified Flow Heun predictor-corrector + Guidance Interval [0.15, 0.85] → Unfold 64×64 RGB', buf: 'WorkV3.x_tmp (24 KB)' },
        esr128: { title: 'Optional Late-PixelShuffle ESRGAN128', shape: '64×64×3 → 128×128×3', prec: 'INT8 (flags_v3 & 1)', ops: '3→32 + 3× scaled-res (>>2) + 32→12 + PixelShuffle 2× + Bilinear skip (streamed in v22/v23)', buf: 'WorkV3.pool (reused)' },
        cond:   { title: 'Live AdaGN Conditioning Rail (t + Class/Coat)', shape: 't_sin(64) → MLP(128) + emb → 2·C', prec: 'INT8 MLP · Q4.11', ops: 'Live time MLP + class/coat embedding (Any/White/Ginger/Silver/Black/Calico) injects (1+γ)·GN(x)+β into every ResBlock', buf: 'Stack (2 KB)' },
        blk:    { title: 'ADM ResBlock (Zero BatchNorm, Zero Clamping)', shape: 'GN→SiLU→NF4→AdaGN→SiLU→NF4⊕', prec: 'NF4-blk36 + isqrt64', ops: 'Exact 64-bit integer √ for GroupNorm, 513-entry linear-interp SiLU LUT, 36-weight NF4 codebook blocks', buf: 'w_tmp (12 KB unpack)' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="430" fill="#FFFFFF"/>`;
        s += `<text x="18" y="20" fill="#0F172A" font-size="9.6" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2E · v20–v23 NATIVE 64×64 RF ADM-U-NET (9.34M NF4-blk36)</text>`;
        s += precisionLegend([
          { pal: 'int16', lbl: 'INT16 Edge' },
          { pal: 'nf4', lbl: 'NF4 4-bit' },
          { pal: 'attn', lbl: '4H MHSA' },
          { pal: 'cond', lbl: 'AdaGN' },
          { pal: 'gan', lbl: 'ESR128' }
        ]);

        // Live AdaGN Conditioning Rail across the top
        s += condRail({
          id: 'cond', pillX: 18, pillW: 196, y: 49, railEndX: 736,
          label: 't_sin→MLP + Coat → AdaGN(γ,β)',
          drops: [{ x: 182, yEnd: 88 }, { x: 274, yEnd: 132 }, { x: 364, yEnd: 174 }, { x: 460, yEnd: 218 }, { x: 556, yEnd: 174 }, { x: 646, yEnd: 132 }, { x: 736, yEnd: 88 }]
        }, uid);

        // Input 64x64 + PixelUnshuffle 2x2 Folding Prism
        s += isoSlab({ id: 's2d', cx: 36, cy: 138, w: 10, h: 98, pal: 'int16', topLbl: '64²', botLbl: 'RGB', botSub: '3ch' });
        s += arrow(49, 138, 66, 138, uid);
        s += foldPrism({ id: 's2d', cx: 98, cy: 138, mode: 'unshuffle', pal: 'int16', topLbl: '64²→32²', botLbl: 'Unshuffle', botSub: '12ch INT16' });
        s += arrow(128, 138, 158, 138, uid);

        // Warm-Amber NF4-blk36 4-Level ADM Hourglass
        s += isoSlab({ id: 'e1', cx: 182, cy: 138, w: 22, h: 82, pal: 'nf4', topLbl: '32²', botLbl: 'ADM E1', botSub: '64ch · NF4', badge: '2×' });
        s += trapezoidOp({ id: 'e2', cx: 228, cy: 164, w: 20, hLeft: 58, hRight: 40, pal: 'nf4', glyph: '↓2' });
        s += isoSlab({ id: 'e2', cx: 274, cy: 178, w: 26, h: 60, pal: 'nf4', topLbl: '16²', botLbl: 'ADM E2', botSub: '128ch · NF4', badge: '2×' });
        s += trapezoidOp({ id: 'e3', cx: 318, cy: 202, w: 20, hLeft: 42, hRight: 28, pal: 'nf4', glyph: '↓2' });
        s += isoSlab({ id: 'e3', cx: 364, cy: 210, w: 30, h: 44, pal: 'nf4', topLbl: '8²', botLbl: 'ADM E3', botSub: '224ch', badge: '2×' });
        // 8x8 Enc 4H MHSA badge with generous vertical clearance below E3
        s += attnDiamond({ id: 'e3', cx: 364, cy: 284, r: 16, heads: 4, label: '4H', sub: '8×8' });

        // Valley: 4x4 Bottleneck + 4H MHSA
        s += trapezoidOp({ id: 'bot', cx: 412, cy: 236, w: 18, hLeft: 28, hRight: 20, pal: 'nf4', glyph: '↓' });
        s += isoSlab({ id: 'bot', cx: 446, cy: 248, w: 26, h: 32, pal: 'nf4', topLbl: '4²', botLbl: 'Bot', botSub: '352ch' });
        s += attnDiamond({ id: 'bot', cx: 492, cy: 248, r: 21, heads: 4, label: '4H', sub: '4×4' });

        // Decoder with Bilinear 2x ↑
        s += trapezoidOp({ id: 'd3', cx: 528, cy: 234, w: 18, hLeft: 20, hRight: 28, pal: 'nf4', glyph: '↑' });
        s += isoSlab({ id: 'd3', cx: 556, cy: 210, w: 30, h: 44, pal: 'nf4', topLbl: '8²', botLbl: 'ADM D3', botSub: '224ch', badge: '2×' });
        s += attnDiamond({ id: 'd3', cx: 556, cy: 284, r: 16, heads: 4, label: '4H', sub: '8×8' });

        s += trapezoidOp({ id: 'd2', cx: 602, cy: 202, w: 20, hLeft: 28, hRight: 42, pal: 'nf4', glyph: '↑B' });
        s += isoSlab({ id: 'd2', cx: 646, cy: 178, w: 26, h: 60, pal: 'nf4', topLbl: '16²', botLbl: 'ADM D2', botSub: '128ch · NF4', badge: '2×' });
        s += trapezoidOp({ id: 'd1', cx: 692, cy: 164, w: 20, hLeft: 40, hRight: 58, pal: 'nf4', glyph: '↑B' });
        s += isoSlab({ id: 'd1', cx: 736, cy: 138, w: 22, h: 82, pal: 'nf4', topLbl: '32²', botLbl: 'D1+Out', botSub: '64→12 INT16', badge: '2×' });

        // Skip Bridges across U-Net Valley
        s += skipBridge(200, 114, 716, 114, 70, 's1 (128 KB)', uid);
        s += skipBridge(294, 160, 626, 160, 118, 's2 (64 KB)', uid);
        s += skipBridge(386, 200, 534, 200, 166, 's3 (28K)', uid);

        // PixelShuffle 2x2 Unfolding Prism + Heun ODE Loop
        s += arrow(758, 138, 780, 138, uid);
        s += foldPrism({ id: 'ps2', cx: 810, cy: 138, mode: 'shuffle', pal: 'int16', topLbl: 'Heun 25×', botLbl: 'Shuffle 2×', botSub: '64×64×3' });

        // Curved Heun ODE feedback loop indicator under the prism
        s += `<path d="M 806,204 C 806,232 736,232 736,206" fill="none" stroke="#1D4ED8" stroke-width="1.15" stroke-dasharray="3,2" marker-end="url(#arx-arr-${uid})"/>`;
        s += `<text x="772" y="232" text-anchor="middle" fill="#1D4ED8" font-size="7.2" font-weight="600" font-family="IBM Plex Mono, monospace">RF ODE v=ε−x₀</text>`;

        // Optional Late-ESRGAN128 Tail
        s += arrow(840, 138, 868, 138, uid, '#047857', `arx-arr-gan-${uid}`);
        s += isoSlab({ id: 'esr128', cx: 904, cy: 138, w: 24, h: 108, pal: 'gan', topLbl: '128² (opt)', botLbl: 'LateESR128', botSub: '32ch + PS2', badge: '2×' });

        // Zoomed ADM Micro-Block Inset (full width bottom-left)
        s += microBlockInset({
          id: 'blk', x: 20, y: 320, w: 636, h: 94, hasResidual: true,
          title: 'ZOOM: ADM RESBLOCK (ZERO BN · ZERO FPU · NF4-blk36)', titleW: 312,
          steps: [
            { t: 'GroupNorm', s: 'exact isqrt64', pal: 'int16' },
            { t: 'SiLU LUT', s: '513-pt Q4.11', pal: 'int16' },
            { t: 'Conv 3×3', s: 'NF4-blk36', pal: 'nf4' },
            { t: 'AdaGN', s: '(1+γ)GN+β', pal: 'cond' },
            { t: 'SiLU LUT', s: '513-pt Q4.11', pal: 'int16' },
            { t: 'Conv 3×3', s: 'NF4-blk36', pal: 'nf4' }
          ],
          footnote: 'NF4-blk36: 36 weights (4×3×3) = 18 packed nibble bytes + 1 scale byte (4.22 bpp) · Unclamped residual skip'
        }, uid);

        // v20 Highlight Card
        s += `<rect x="672" y="320" width="292" height="94" rx="4" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.15"/>`;
        s += `<text x="686" y="339" fill="#78350F" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">WHY SPACE-TO-DEPTH + NF4 WINS</text>`;
        s += `<text x="686" y="356" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• 9.34M params in 5.66 MB (2× capacity in same RAM).</text>`;
        s += `<text x="686" y="371" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• Native 64×64 RF ODE: zero SR blur, zero 2×2 grid.</text>`;
        s += `<text x="686" y="386" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• Guidance Interval [0.15, 0.85] stops CFG oversat.</text>`;
        s += `<text x="686" y="402" fill="#B45309" font-size="7.6" font-weight="600" font-family="IBM Plex Mono, monospace">v20: P(Persian) 89.6% · Aligned FID64 145.5</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 6. v24 — 11-Block 16×16×4 Latent RF DiT (N=64) + 375 KB f=4 GAN-VAE
     * ----------------------------------------------------------------------- */
    v24: {
      fam: 'v24',
      figNum: 'FIG. 2F',
      title: 'v24 — 11-Block Latent RF DiT (16×16×4, N=64) + 375 KB f=4 GAN-VAE Pyramid',
      summary: '5.3 MB PERSIAN.BIN v4 · 11 DiT Blocks (d=192, 3H, MLP=768) + AdaLN-Single + 375 KB f=4 GAN-VAE Decoder',
      nodes: {
        z:      { title: 'Latent Noise Tensor z_t (16×16×4)', shape: '16×16×4 (1,024 ints)', prec: 'Q4.11 INT16', ops: '16× fewer spatial pixels than 64×64×3! Fast RF ODE in compact 4-channel VAE latent space', buf: 'z_buf (4 KB)' },
        patch:  { title: '2×2 Patchify + Sinusoidal PosEmb', shape: '16×16×4 → 64×16 → 64×192', prec: 'INT16 Boundary (fmt=1)', ops: 'PixelUnshuffle 2×2 turns 16×16×4 into N=64 tokens × 16ch, linear-projected to d=192 + pos_emb_q11', buf: 'tok_a (24 KB)' },
        adaln:  { title: 'AdaLN-Single Global Conditioning Rail', shape: 't_sin(64)→MLP(192)+class → 6×192', prec: 'INT8 MLP · Q4.11', ops: 'PixArt-style shared AdaLN-Single computes global (β₁,γ₁,α₁,β₂,γ₂,α₂) once per step + tiny per-block bias', buf: 'adaln_buf (2.3 KB)' },
        dit:    { title: '11× Isometric DiT Transformer Blocks', shape: 'N=64 tokens, d=192, 3H, MLP=768', prec: 'INT8 / NF4 · GELU LUT', ops: 'Each block: RMSNorm(isqrt64) → AdaLN → 3-Head MHSA (3×64) → ×α₁ ⊕ → RMSNorm → AdaLN → GELU(513-LUT) MLP → ×α₂ ⊕', buf: 'tok_a / tok_b (48 KB)' },
        unp:    { title: 'Final AdaLN + Unpatchify + RF Heun ODE', shape: '64×192 → 64×16 → 16×16×4', prec: 'INT16 Boundary (fmt=1)', ops: 'Final RMSNorm + 2·d AdaLN + INT16 projection → velocity v_θ(z_t, t) → Heun ODE step in latent space', buf: 'z_buf / v_buf (12 KB)' },
        vae16:  { title: 'f=4 GAN-VAE Stage 1 (16×16)', shape: '16×16×4 → 16×16×112', prec: 'INT16 In + INT8 Res', ops: 'dec_in (INT16) + 2× VAEResBlock (GroupNorm + SiLU LUT + Conv3×3) @ 16×16', buf: 'g_pool (375 KB)' },
        vae32:  { title: 'f=4 GAN-VAE Stage 2 (32×32)', shape: '16²×112 → Bilinear 2× → 32²×64', prec: 'INT8 Conv · Q4.11', ops: 'Pure-integer Bilinear 2× upsampling + 2× VAEResBlock (112→64ch)', buf: 'g_pool (reused)' },
        vae64:  { title: 'f=4 GAN-VAE Stage 3 (64×64 RGB)', shape: '32²×64 → Bilinear 2× → 64²×32 → 3', prec: 'INT8 + INT16 Out', ops: 'Bilinear 2× + VAEResBlocks (64→32) + OutGN + SiLU + INT16 OutConv → crisp 64×64 RGB cat!', buf: 'g_pool (375 KB peak)' },
        esr128: { title: 'Optional 128×128 Strip Upscaler', shape: '64×64×3 → 128×128×3', prec: 'INT8 (flags_v4 & 1)', ops: '5-layer LateESRGAN128 PixelShuffle 2× strip decoder reusing g_pool', buf: 'g_pool (reused)' },
        blk:    { title: 'ZOOM: DiT Transformer Block (v4)', shape: 'N=64 × d=192 (3H MHSA + 4× MLP)', prec: 'RMSNorm + GELU 513-LUT', ops: 'Zero floating point: exact isqrt64 RMSNorm, EXP_LUT 3H softmax, 513-entry linear-interp GELU LUT', buf: 'tok_a ↔ tok_b (24 KB)' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="430" fill="#FFFFFF"/>`;
        s += `<text x="18" y="20" fill="#0F172A" font-size="9.6" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2F · v24 11-BLOCK LATENT RF DiT (N=64) + f=4 GAN-VAE PYRAMID</text>`;
        s += precisionLegend([
          { pal: 'int16', lbl: 'INT16 Edge' },
          { pal: 'attn', lbl: 'DiT Blocks' },
          { pal: 'cond', lbl: 'AdaLN' },
          { pal: 'gan', lbl: 'f=4 VAE' }
        ]);

        // Stage containers: Left = Latent DiT (N=64) | Right = f=4 GAN-VAE Isometric Pyramid
        s += `<rect x="16" y="34" width="528" height="270" rx="4" fill="#FAF8FF" stroke="#C4B5FD" stroke-width="1.15" stroke-dasharray="4,3"/>`;
        s += `<text x="26" y="49" fill="#4C1D95" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">STAGE 1 · LATENT RECTIFIED FLOW DiT (16×16×4 · 25-STEP HEUN)</text>`;

        s += `<rect x="558" y="34" width="406" height="270" rx="4" fill="#F5FDF9" stroke="#6EE7B7" stroke-width="1.15" stroke-dasharray="4,3"/>`;
        s += `<text x="568" y="49" fill="#047857" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">STAGE 2 · 375 KB f=4 GAN-VAE DECODER PYRAMID (1-PASS)</text>`;

        // AdaLN-Single Conditioning Rail inside Stage 1
        s += condRail({
          id: 'adaln', pillX: 40, pillW: 214, y: 74, railEndX: 484,
          label: 'AdaLN-Single (6×192) + Block Bias',
          drops: [{ x: 300, yEnd: 112 }, { x: 342, yEnd: 112 }, { x: 384, yEnd: 112 }, { x: 474, yEnd: 134 }]
        }, uid);

        // Latent 16x16x4 Slab
        s += isoSlab({ id: 'z', cx: 52, cy: 178, w: 18, h: 52, pal: 'int16', topLbl: '16×16', botLbl: 'Latent z_t', botSub: '4ch · 4 KB' });
        s += arrow(74, 178, 102, 178, uid);

        // Patchify 2x2 -> 64x192 Token Matrix
        s += `<g class="arx-node" data-nid="patch">`;
        s += `<rect class="arx-shape" x="106" y="136" width="84" height="84" rx="4" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.3"/>`;
        // Mini 8x8 token grid inside
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            s += `<rect x="${116 + c * 16}" y="${146 + r * 14}" width="13" height="11" rx="1" fill="#EFF6FF" stroke="#3B82F6" stroke-width="0.7"/>`;
          }
        }
        s += `<text x="148" y="213" text-anchor="middle" fill="#1E3A8A" font-size="7.6" font-weight="700" font-family="IBM Plex Mono, monospace">N=64 · d=192</text>`;
        s += `<text x="148" y="128" text-anchor="middle" fill="#0F172A" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">Patchify 2×2</text>`;
        s += `<text x="148" y="233" text-anchor="middle" fill="#1E3A8A" font-size="8" font-weight="700" font-family="IBM Plex Sans, sans-serif">+ PosEmb</text>`;
        s += `<text x="148" y="244" text-anchor="middle" fill="#64748B" font-size="7.3" font-family="IBM Plex Mono, monospace">16→192 INT16</text>`;
        s += `</g>`;
        s += arrow(190, 178, 224, 178, uid);

        // 11x Stacked Isometric DiT Transformer Blocks!
        s += `<g class="arx-node" data-nid="dit">`;
        const stackOffsets = [24, 16, 8, 0];
        stackOffsets.forEach((off, idx) => {
          const isFront = idx === stackOffsets.length - 1;
          const bx = 232 + off, by = 136 - off * 0.65;
          s += `<rect class="arx-shape" x="${bx}" y="${by}" width="150" height="96" rx="4" fill="${isFront ? '#EDE9FE' : (idx === 2 ? '#DDD6FE' : '#C4B5FD')}" stroke="#6D28D9" stroke-width="${isFront ? 1.5 : 1}"/>`;
        });
        // Interior glyphs on front DiT block
        s += `<text x="307" y="156" text-anchor="middle" fill="#4C1D95" font-size="10.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">11× DiT Blocks</text>`;
        s += `<rect x="246" y="164" width="122" height="22" rx="3" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1"/>`;
        s += `<text x="307" y="178" text-anchor="middle" fill="#5B21B6" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">3-Head MHSA (N=64)</text>`;
        s += `<rect x="246" y="192" width="122" height="22" rx="3" fill="#F5F3FF" stroke="#7C3AED" stroke-width="1"/>`;
        s += `<text x="307" y="206" text-anchor="middle" fill="#5B21B6" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">GELU MLP (192→768)</text>`;
        s += `<text x="307" y="226" text-anchor="middle" fill="#6D28D9" font-size="7.4" font-family="IBM Plex Mono, monospace">RMSNorm + AdaLN + ⊕</text>`;
        s += `</g>`;

        // Unpatchify + Heun ODE Loop
        s += arrow(408, 178, 434, 178, uid);
        s += isoSlab({ id: 'unp', cx: 474, cy: 178, w: 30, h: 60, pal: 'int16', topLbl: '16×16×4', botLbl: 'Unpatchify', botSub: 'Heun ODE', badge: 'v_θ' });

        // Curved ODE loop arrow back to Latent z_t
        s += `<path d="M 474,242 C 474,284 52,284 52,240" fill="none" stroke="#6D28D9" stroke-width="1.2" stroke-dasharray="4,3" marker-end="url(#arx-arr-${uid})"/>`;
        s += `<rect x="192" y="272" width="144" height="14" rx="2" fill="#FFFFFF" opacity="0.94"/>`;
        s += `<text x="264" y="282" text-anchor="middle" fill="#6D28D9" font-size="7.6" font-weight="700" font-family="IBM Plex Mono, monospace">Latent RF Loop: z ← z − Δt·v_θ</text>`;

        // Handoff to Stage 2: f=4 GAN-VAE Isometric Expanding Pyramid!
        s += arrow(504, 178, 574, 178, uid, '#047857', `arx-arr-gan-${uid}`);

        s += isoSlab({ id: 'vae16', cx: 604, cy: 178, w: 36, h: 48, pal: 'gan', topLbl: '16×16', botLbl: 'VAE L1', botSub: '4→112ch', badge: '2×' });
        s += trapezoidOp({ id: 'vae32', cx: 658, cy: 178, w: 26, hLeft: 44, hRight: 66, pal: 'gan', glyph: '↑2B' });
        s += isoSlab({ id: 'vae32', cx: 706, cy: 178, w: 28, h: 72, pal: 'gan', topLbl: '32×32', botLbl: 'VAE L2', botSub: '64ch', badge: '2×' });
        s += trapezoidOp({ id: 'vae64', cx: 754, cy: 178, w: 26, hLeft: 66, hRight: 94, pal: 'gan', glyph: '↑2B' });
        s += isoSlab({ id: 'vae64', cx: 800, cy: 178, w: 22, h: 98, pal: 'gan', topLbl: '64×64', botLbl: 'VAE Out', botSub: '32→3 RGB' });

        s += arrow(824, 178, 868, 178, uid, '#047857', `arx-arr-gan-${uid}`);
        s += isoSlab({ id: 'esr128', cx: 904, cy: 178, w: 22, h: 122, pal: 'gan', topLbl: '128² (opt)', botLbl: 'ESR128', botSub: 'Strip PS2', badge: '2×' });

        // Zoomed DiT Micro-Block Inset
        s += microBlockInset({
          id: 'blk', x: 20, y: 320, w: 636, h: 94, hasResidual: true,
          title: 'ZOOM: PURE-INTEGER DiT BLOCK (persian_v4.h)', titleW: 274,
          steps: [
            { t: 'RMSNorm', s: 'isqrt64', pal: 'int16' },
            { t: 'AdaLN', s: '(1+γ₁)x+β₁', pal: 'cond' },
            { t: '3H MHSA', s: '64t · EXP_LUT', pal: 'attn' },
            { t: 'RMSNorm', s: '×α₁ ⊕', pal: 'int16' },
            { t: 'AdaLN', s: '(1+γ₂)x+β₂', pal: 'cond' },
            { t: 'GELU MLP', s: '192→768→192', pal: 'attn' }
          ],
          footnote: '513-entry linear-interpolated GELU LUT in Q4.11 · Zero floating point · 24 KB token ping-pong'
        }, uid);

        // Latent Paradigm Card
        s += `<rect x="672" y="320" width="292" height="94" rx="4" fill="#F5F3FF" stroke="#A78BFA" stroke-width="1.15"/>`;
        s += `<text x="686" y="339" fill="#4C1D95" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">WHY LATENT DiT + f=4 VAE ON 386?</text>`;
        s += `<text x="686" y="356" fill="#2E1065" font-size="8" font-family="IBM Plex Sans, sans-serif">• N=64 tokens → tiny 64×64 attention matrix per block!</text>`;
        s += `<text x="686" y="371" fill="#2E1065" font-size="8" font-family="IBM Plex Sans, sans-serif">• Every token attends globally across 11 layers (no U-Net skips).</text>`;
        s += `<text x="686" y="386" fill="#2E1065" font-size="8" font-family="IBM Plex Sans, sans-serif">• 375 KB f=4 GAN-VAE decodes 16×16×4 → 64×64×3 once.</text>`;
        s += `<text x="686" y="402" fill="#6D28D9" font-size="7.6" font-weight="600" font-family="IBM Plex Mono, monospace">First Latent Diffusion Transformer on an Intel 80386!</text>`;
        return s;
      }
    }
  };

  function famForVersion(ver) {
    if (!ver) return 'v20';
    const m = String(ver).match(/v(\d+)/i);
    if (!m) return 'v20';
    const n = Number(m[1]);
    if (n <= 1) return 'v1';
    if (n <= 5) return 'v2';
    if (n <= 11) return 'v6';
    if (n <= 19) return 'v12';
    if (n <= 23) return 'v20';
    return 'v24';
  }

  function renderArchFigure(svgEl, captionEl, summaryEl, fam) {
    const fig = ARCH_FIGURES[fam] || ARCH_FIGURES.v20;
    if (summaryEl) summaryEl.textContent = fig.summary;
    if (!svgEl) return;

    svgEl.setAttribute('viewBox', fam === 'v20' || fam === 'v24' ? '0 0 980 430' : (fam === 'v12' ? '0 0 980 425' : '0 0 980 420'));
    svgEl.innerHTML = fig.render(fam);

    const nodeIds = Object.keys(fig.nodes);
    const selectNode = (nid) => {
      const info = fig.nodes[nid] || fig.nodes[nodeIds[0]];
      svgEl.querySelectorAll('.arx-node').forEach(g => {
        g.classList.toggle('active', g.dataset.nid === nid);
      });
      if (captionEl && info) {
        captionEl.innerHTML = `
          <div class="arx-cap-head">
            <span class="arx-cap-fig">${esc(fig.figNum)}</span>
            <strong class="arx-cap-title">${esc(info.title)}</strong>
          </div>
          <div class="arx-cap-grid">
            <div><span class="arx-cap-k">SHAPE</span><span class="arx-cap-v">${esc(info.shape)}</span></div>
            <div><span class="arx-cap-k">PRECISION</span><span class="arx-cap-v">${esc(info.prec)}</span></div>
            <div><span class="arx-cap-k">RAM BUFFER</span><span class="arx-cap-v">${esc(info.buf)}</span></div>
          </div>
          <div class="arx-cap-ops"><span class="arx-cap-k">OPERATIONS</span> ${esc(info.ops)}</div>
        `;
      }
    };

    svgEl.querySelectorAll('.arx-node').forEach(g => {
      const nid = g.dataset.nid;
      g.addEventListener('mouseenter', () => selectNode(nid));
      g.addEventListener('click', () => selectNode(nid));
    });
    selectNode(nodeIds[0]);
  }

  global.PersianDiagrams = {
    METRIC_SPECS: METRIC_SPECS,
    ARCH_FIGURES: ARCH_FIGURES,
    famForVersion: famForVersion,
    renderMetricExplainer: renderMetricExplainer,
    renderArchFigure: renderArchFigure
  };
})(window);
