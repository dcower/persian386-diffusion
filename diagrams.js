/*
 * PERSIAN386 — Technical Architecture & Evaluation Diagrams
 * Standalone module providing:
 *   1. Interactive Evaluation Pipeline SVG + Metrics Explainer (Act 1)
 *   2. 8 Interactive Model Architecture Figures (Act 2: v1..v27 across 4 paradigms)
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
   * SHARED PAPER PALETTE (pastel fills + crisp dark technical strokes)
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
      name: '386 INT8 FID (N=16 / N=64 vs Oxford Persians)',
      shortName: 'FID ↓',
      direction: 'Lower is better',
      badgeColor: '#1D4ED8',
      badgeBg: '#EFF6FF',
      formula: 'FID = ‖μ_g − μ_r‖₂² + Tr(Σ_g + Σ_r − 2·(Σ_g Σ_r)^½)   [512-d ResNet18 pool]',
      plain: 'Measures the distance between generated cats and real Oxford-IIIT Persian photos in frozen ImageNet ResNet18 feature space (512 dimensions, bicubic-resized to 224×224). Penalizes both mean feature shift (‖μ_g − μ_r‖²) and covariance mismatch (trace term).',
      caveat: 'Why N=16 has a ~174 floor: 16 samples in 512 dimensions produce a rank-≤15 covariance matrix, creating a finite-sample floor (~174 even for real-vs-real). Because FID includes covariance Σ_g, it also catches mode collapse: v26 scores 92.6% Sim yet 302.4 FID64 because its samples collapse onto one prototype (Σ_g ≈ 0).',
      benchmarks: [
        { label: 'v1 (32×32 blob)', val: '535.1', pct: 100, note: '118K INT8' },
        { label: 'v26 (R3GAN collapse)', val: '304.7 / 302.4', pct: 57, note: 'Div 0.05%' },
        { label: 'v19 (ESRGAN-64)', val: '229.8', pct: 43, note: '64×64 Q4.11' },
        { label: 'v27 (MaskGIT+VQ)', val: '245.5 / 226.4', pct: 42, note: 'N=16 / N=64' },
        { label: 'v23 (8-Step RF)', val: '214.7 / 154.2', pct: 29, ref: true, note: 'Best N=64' }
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
      name: 'Aligned FID (vs 1,202 Eye-Nose Aligned Persians)',
      shortName: 'Aligned FID ↓',
      direction: 'Lower is better',
      badgeColor: '#1D4ED8',
      badgeBg: '#EFF6FF',
      formula: 'Aligned FID = Fréchet(ResNet18(gen), ResNet18(data_v2/persian_aligned_{64,128}.npy))',
      plain: 'Same ResNet18 Fréchet Distance formula, evaluated against 1,202 eye-and-nose aligned real Persian faces in data_v2/. Removes framing variance from legacy Oxford crops so facial geometry, fur texture, and spread drive the score.',
      caveat: 'Defined for 64×64+ models (v12–v27). Pairing Aligned FID with N=64 cuts small-sample covariance bias: v22 hits 141.3 and 8-step v23 hits 143.4, whereas mode-collapsed v26 stays stuck at 273.6 even with 93.4% Sim.',
      benchmarks: [
        { label: 'v13 (64×64 SR)', val: '402.7', pct: 95, note: 'N=16' },
        { label: 'v26 (R3GAN N=64)', val: '273.6', pct: 65, note: 'Collapsed Σ_g' },
        { label: 'v27 (MaskGIT N=64)', val: '194.8', pct: 46, note: 'f=8 VQGAN' },
        { label: 'v23 (8-Step RF N=64)', val: '143.4', pct: 34, note: '8 NFEs, 128²' },
        { label: 'v22 (Coat RF N=64)', val: '141.3', pct: 33, ref: true, note: 'Lowest overall' }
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
      name: 'Persian Cosine Similarity % (Centroid Alignment)',
      shortName: 'Sim % ↑',
      direction: 'Higher is better (read with Diversity)',
      badgeColor: '#1D4ED8',
      badgeBg: '#EFF6FF',
      formula: 'Sim % = (100 / N) · Σᵢ ⟨ eᵢ / ‖eᵢ‖₂ ,  μ̂_real ⟩    where μ̂_real = norm(mean(ê_r))',
      plain: 'Projects each generated image onto the 512-d ResNet18 unit sphere and averages its cosine similarity to the normalized centroid μ̂_real of real Persian photos. Has no small-N covariance bias.',
      caveat: 'Sim % is blind to mode collapse. v26 (Single-Pass R3GAN) scores the highest Sim on the board (92.6% legacy / 93.4% aligned) because it outputs almost the exact same sharp Persian face on every seed (Diversity = 0.05%). Always read Sim % alongside Diversity % and FID.',
      benchmarks: [
        { label: 'v1 (32×32 blob)', val: '62.6%', pct: 63, note: 'Blurry' },
        { label: 'v10 (4×4 Attn)', val: '83.9%', pct: 84, note: '32×32 peak' },
        { label: 'v23 (8-Step RF)', val: '90.2%', pct: 90, ref: true, note: 'N=64 · Div 13.9%' },
        { label: 'v27 (MaskGIT+VQ)', val: '92.3%', pct: 92, note: 'Aligned · Div 5.1%' },
        { label: 'v26 (R3GAN collapse)', val: '93.4%', pct: 93, note: 'Aligned · Div 0.07%' }
      ],
      extractVal: (it) => {
        if (!it) return '—';
        const c = it.c_int8_sim != null ? it.c_int8_sim.toFixed(1) + '%' : '—';
        const p = it.persian_sim != null ? it.persian_sim.toFixed(1) + '%' : '—';
        const a = it.c_int8_aligned_sim != null ? ` · Aligned: ${it.c_int8_aligned_sim.toFixed(1)}%` : '';
        return `386 INT8: ${c} · PyTorch FP32: ${p}${a}`;
      }
    },
    diversity: {
      key: 'diversity',
      chartKey: 'c_int8_diversity',
      branch: 'A',
      name: 'Sample Diversity % (Pairwise ResNet18 Cosine Distance)',
      shortName: 'Diversity ↑',
      direction: 'Higher = wider spread (real 128² ref: 20.1%)',
      badgeColor: '#0369A1',
      badgeBg: '#F0F9FF',
      formula: 'Diversity % = 100 · (1 − mean_{i≠j} ⟨ ê_i, ê_j ⟩)   [512-d ResNet18 unit vectors]',
      plain: 'Measures mean pairwise cosine distance across all generated cats in a grid (N=16 or N=64). Real aligned Persian photos sit at 20.1% (128×128) and 23.5% (64×64). Values near 0% mean every seed renders nearly identical pixels.',
      caveat: 'Explains the v26 paradox directly: v26 (R3GAN) reaches 93.4% Sim yet 273.6 Aligned FID64 because Diversity collapses to 0.05% (N=16) / 0.07% (N=64). Rectified Flow (v20: 20.3%, v22: 16.4%, v23: 13.9%) preserves real variation across seeds; MaskGIT (v27: 5.1–6.0%) stays 70× more diverse than v26 though narrower than diffusion due to top-k sampling.',
      benchmarks: [
        { label: 'v26 (R3GAN collapse)', val: '0.05% / 0.07%', pct: 2, note: 'Single-mode' },
        { label: 'v27 (MaskGIT+VQ)', val: '6.0% / 5.1%', pct: 25, note: 'Narrow top-k' },
        { label: 'v23 (8-Step RF)', val: '13.1% / 13.9%', pct: 56, note: 'Distilled RF' },
        { label: 'v20 (Native 64² RF)', val: '21.6% / 20.3%', pct: 86, note: 'Full spread' },
        { label: 'Real Aligned 128² / 64²', val: '20.1% / 23.5%', pct: 94, ref: true, note: 'Ground truth' }
      ],
      extractVal: (it) => {
        if (!it || it.c_int8_diversity == null) return '—';
        const c16 = it.c_int8_diversity.toFixed(2) + '%';
        const p16 = it.pt_diversity != null ? it.pt_diversity.toFixed(2) + '%' : '—';
        const extra = it.c_int8_diversity64 != null ? ` · N=64: ${it.c_int8_diversity64.toFixed(2)}% (FP32 ${it.pt_diversity64?.toFixed(2) ?? '—'}%)` : '';
        return `386 INT8: ${c16} · PyTorch FP32: ${p16}${extra}`;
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
      plain: 'Scores each generated cat with an independent frozen Vision Transformer (dima806/cat_breed_image_detection, ViT-B/16 trained on 48 cat breeds) and averages the softmax probability on class 31 ("Persian").',
      caveat: 'Caught a dataset blind spot: v19 had strong FID (229.8) yet scored only 53.8% P(Persian) because AFHQv2 mixed domestic shorthairs into training. Filtering to 1,202 ViT-verified Persians in data_v2/ lifted v20–v21 to 89.6–90.1%, matching real Persian photos (87.6%).',
      benchmarks: [
        { label: 'v1 (32×32 blob)', val: '3.1%', pct: 4, note: 'Not a cat' },
        { label: 'v19 (ESRGAN-64)', val: '53.8%', pct: 58, note: 'Mixed breeds' },
        { label: 'v23 (8-Step RF N=64)', val: '83.7%', pct: 90, note: '5 coat classes' },
        { label: 'Real Persian Photos', val: '87.6%', pct: 95, ref: true, note: 'Real reference' },
        { label: 'v20 / v21 (N=64)', val: '89.6% / 90.1%', pct: 97, note: '386 NF4 RF' }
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
      direction: 'Higher = crisper fur/whiskers (compare at same resolution)',
      badgeColor: '#047857',
      badgeBg: '#ECFDF5',
      formula: 'lap_var = Var( K_lap * Y ),   K_lap = [[0,1,0],[1,-4,1],[0,1,0]],   Y = luma ∈ [0,1]',
      plain: 'Converts each tile to grayscale luminance [0,1], applies the 3×3 discrete Laplacian stencil, and takes the variance over interior pixels. Measures high-frequency edge energy in fur strands, whiskers, and eye catchlights.',
      caveat: 'Only compare lap_var at matching resolutions (32×32 has larger pixel-to-pixel jumps than 128×128). At 64×64, L1 SR (v17: 0.0052) blurred fur while ESRGAN (v19: 0.0132) and native RF (v20: 0.0141) recovered texture. At 128×128, v26 hits 0.0154 and v27 hits 0.0080.',
      benchmarks: [
        { label: 'v17 (64² L1 SR)', val: '0.0052', pct: 18, note: '64×64 soft' },
        { label: 'v27 (128² MaskGIT)', val: '0.0080', pct: 28, note: 'f=8 VQGAN' },
        { label: 'v20 (64² Native RF)', val: '0.0141', pct: 49, note: 'No SR needed' },
        { label: 'v26 (128² R3GAN)', val: '0.0154', pct: 54, note: 'Sharpest 128²' },
        { label: 'Real 64×64 Persians', val: '0.0285', pct: 100, ref: true, note: 'Real fur ref' }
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
      direction: '1.000 = isotropic pixels (>1.15 = 2×2 upscaling grid)',
      badgeColor: '#047857',
      badgeBg: '#ECFDF5',
      formula: 'ratio_2x2 = mean(|Δ_across_2x2|) / mean(|Δ_within_2x2|),   contrast_std = σ(RGB)',
      plain: 'Divides average pixel jumps across even/odd 2×2 boundaries by jumps inside each 2×2 cell. Nearest-neighbor upsampling leaves flat 2×2 blocks (ratio > 1.15). Paired with global contrast_std (real photos ≈ 0.246) to detect low-contrast collapse.',
      caveat: 'v12–v17 used nearest-neighbor 2× upsampling (ratio 1.20–1.33). PixelShuffle + Bilinear skip in v19 (0.998), native 64×64 in v20 (1.012), R3GAN in v26 (1.028), and f=8 VQGAN in v27 (0.979) remove 2×2 blocking.',
      benchmarks: [
        { label: 'v14 (Nearest-2× SR)', val: '1.331', pct: 98, note: 'Strong 2×2 grid' },
        { label: 'v23 (LateESR128)', val: '1.242', pct: 78, note: '64→128 residual' },
        { label: 'v25 (64ch×8 Refiner)', val: '1.126', pct: 46, note: 'Streamed 128²' },
        { label: 'v26 / v27 (Native 128²)', val: '1.028 / 0.979', pct: 12, note: 'Isotropic 128²' },
        { label: 'v19 / Real Ideal', val: '0.998 / 1.000', pct: 6, ref: true, note: 'Ideal 1.000' }
      ],
      extractVal: (it) => {
        if (!it || it.c_int8_2x2_ratio == null) return '—';
        return `2×2 Ratio: ${it.c_int8_2x2_ratio.toFixed(3)} (FP32 ${it.pt_2x2_ratio?.toFixed(3) ?? '—'}) · Contrast σ: ${it.c_int8_contrast_std?.toFixed(3) ?? '—'} (real ~0.246)`;
      }
    }
  };

  function renderEvalPipelineSvg(activeMetricKey) {
    const spec = METRIC_SPECS[activeMetricKey] || METRIC_SPECS.fid;
    const activeBranch = spec.branch;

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

    s += `<rect x="0" y="0" width="960" height="424" fill="#FFFFFF"/>`;
    // Branch lane backgrounds
    s += `<rect x="178" y="12" width="768" height="184" rx="4" fill="#F8FAFF" stroke="${activeBranch === 'A' ? '#93C5FD' : '#E2E8F0'}" stroke-width="${activeBranch === 'A' ? 1.4 : 0.9}" opacity="${opA}"/>`;
    s += `<rect x="178" y="206" width="768" height="92" rx="4" fill="#FAF8FF" stroke="${activeBranch === 'B' ? '#C4B5FD' : '#E2E8F0'}" stroke-width="${activeBranch === 'B' ? 1.4 : 0.9}" opacity="${opB}"/>`;
    s += `<rect x="178" y="308" width="768" height="104" rx="4" fill="#F5FDF9" stroke="${activeBranch === 'C' ? '#6EE7B7' : '#E2E8F0'}" stroke-width="${activeBranch === 'C' ? 1.4 : 0.9}" opacity="${opC}"/>`;

    s += `<text x="188" y="27" fill="#1D4ED8" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace" opacity="${opA}">BRANCH A · RESNET18 FEATURE GEOMETRY (512-d)</text>`;
    s += `<text x="188" y="221" fill="#6D28D9" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace" opacity="${opB}">BRANCH B · INDEPENDENT BREED CLASSIFIER (48 CAT BREEDS)</text>`;
    s += `<text x="188" y="323" fill="#047857" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace" opacity="${opC}">BRANCH C · PIXEL-SPACE HIGH-FREQUENCY &amp; ARTIFACT FORENSICS</text>`;

    // Left Column: Generated Grid + Real Reference Cylinder
    s += `<g class="eval-node" data-explain="fid">`;
    s += `<rect x="34" y="76" width="82" height="82" rx="2" fill="#E2E8F0" stroke="#64748B" stroke-width="1"/>`;
    s += `<rect x="28" y="82" width="82" height="82" rx="2" fill="#F1F5F9" stroke="#475569" stroke-width="1"/>`;
    s += `<rect x="22" y="88" width="82" height="82" rx="2" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.3"/>`;
    const tileCols = ['#E8C59E','#D4A373','#F4ECE1','#C69B7B','#B8A99A','#E6CCB2','#DDA15E','#EDE0D4','#D6CCC2','#C8B6A6','#F3D5B5','#A4907C','#E3D5CA','#D5BDAF','#FAEDCD','#B08968'];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const tx = 26 + c * 18.5, ty = 92 + r * 18.5;
        s += `<rect x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" width="16" height="16" rx="1" fill="${tileCols[r * 4 + c]}" stroke="#94A3B8" stroke-width="0.5"/>`;
        s += `<circle cx="${(tx + 8).toFixed(1)}" cy="${(ty + 9).toFixed(1)}" r="4.2" fill="#FFFFFF" opacity="0.48"/>`;
      }
    }
    s += `<text x="64" y="185" text-anchor="middle" fill="#0F172A" font-size="10" font-weight="700" font-family="IBM Plex Sans, sans-serif">Generated Grid</text>`;
    s += `<text x="64" y="198" text-anchor="middle" fill="#475569" font-size="8.5" font-family="IBM Plex Mono, monospace">N=16 (4×4) / N=64 (8×8)</text>`;
    s += `<text x="64" y="210" text-anchor="middle" fill="#64748B" font-size="8" font-family="IBM Plex Mono, monospace">32² / 64² / 128² RGB</text>`;
    s += `</g>`;

    s += `<g class="eval-node" data-explain="aligned_fid" opacity="${activeBranch === 'A' ? 1 : 0.65}">`;
    s += `<path d="M 24 274 L 24 338 A 42 11 0 0 0 108 338 L 108 274 Z" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.25"/>`;
    s += `<ellipse cx="66" cy="274" rx="42" ry="11" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.25"/>`;
    s += `<path d="M 24 296 A 42 11 0 0 0 108 296" fill="none" stroke="#93C5FD" stroke-width="1" stroke-dasharray="3,2"/>`;
    s += `<path d="M 24 317 A 42 11 0 0 0 108 317" fill="none" stroke="#93C5FD" stroke-width="1" stroke-dasharray="3,2"/>`;
    s += `<text x="66" y="294" text-anchor="middle" fill="#1E3A8A" font-size="8.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Oxford Real (200)</text>`;
    s += `<text x="66" y="314" text-anchor="middle" fill="#1E3A8A" font-size="8.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Aligned v2 (1,202)</text>`;
    s += `<text x="66" y="335" text-anchor="middle" fill="#1D4ED8" font-size="7.8" font-family="IBM Plex Mono, monospace">ref div: 20.1–23.5%</text>`;
    s += `<text x="66" y="364" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Real Persian Refs</text>`;
    s += `<text x="66" y="376" text-anchor="middle" fill="#64748B" font-size="8" font-family="IBM Plex Mono, monospace">(μ_r, Σ_r, μ̂_r)</text>`;
    s += `</g>`;

    // Distribution bus
    s += `<path d="M 114 126 C 145 126, 146 98, 194 98" fill="none" stroke="${activeBranch === 'A' ? '#1D4ED8' : '#94A3B8'}" stroke-width="${activeBranch === 'A' ? 2 : 1.25}" marker-end="url(#${activeBranch === 'A' ? 'ev-arr-blue' : 'ev-arr-slate'})"/>`;
    s += `<path d="M 108 304 C 154 304, 152 122, 194 122" fill="none" stroke="${activeBranch === 'A' ? '#1D4ED8' : '#94A3B8'}" stroke-width="${activeBranch === 'A' ? 1.5 : 1}" stroke-dasharray="4,3" marker-end="url(#${activeBranch === 'A' ? 'ev-arr-blue' : 'ev-arr-slate'})" opacity="${opA}"/>`;
    s += `<path d="M 114 136 C 148 136, 142 258, 194 258" fill="none" stroke="${activeBranch === 'B' ? '#6D28D9' : '#94A3B8'}" stroke-width="${activeBranch === 'B' ? 2 : 1.25}" marker-end="url(#${activeBranch === 'B' ? 'ev-arr-violet' : 'ev-arr-slate'})"/>`;
    s += `<path d="M 114 146 C 142 146, 134 362, 194 362" fill="none" stroke="${activeBranch === 'C' ? '#047857' : '#94A3B8'}" stroke-width="${activeBranch === 'C' ? 2 : 1.25}" marker-end="url(#${activeBranch === 'C' ? 'ev-arr-green' : 'ev-arr-slate'})"/>`;

    // BRANCH A: ResNet18 -> 512-d -> FID / Sim / Diversity
    s += `<g opacity="${opA}">`;
    s += `<g class="eval-node" data-explain="fid">`;
    s += `<polygon points="198,66 332,82 332,140 198,156" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.35"/>`;
    s += `<line x1="234" y1="70.5" x2="234" y2="151.5" stroke="#93C5FD" stroke-width="0.9"/>`;
    s += `<line x1="270" y1="75" x2="270" y2="147" stroke="#93C5FD" stroke-width="0.9"/>`;
    s += `<line x1="304" y1="79" x2="304" y2="143" stroke="#93C5FD" stroke-width="0.9"/>`;
    s += `<text x="260" y="104" text-anchor="middle" fill="#1E3A8A" font-size="10.5" font-weight="700" font-family="IBM Plex Sans, sans-serif">Frozen ResNet18</text>`;
    s += `<text x="260" y="118" text-anchor="middle" fill="#1D4ED8" font-size="8.2" font-family="IBM Plex Mono, monospace">Bicubic 224² → fc=Id</text>`;
    s += `<text x="260" y="131" text-anchor="middle" fill="#3B82F6" font-size="7.8" font-family="IBM Plex Mono, monospace">ImageNet-1K weights</text>`;
    s += `</g>`;

    s += `<line x1="332" y1="111" x2="354" y2="111" stroke="#1D4ED8" stroke-width="1.4" marker-end="url(#ev-arr-blue)"/>`;
    s += `<rect x="358" y="83" width="24" height="56" rx="2" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.25"/>`;
    for (let k = 0; k < 7; k++) {
      s += `<line x1="362" y1="${90 + k * 7}" x2="378" y2="${90 + k * 7}" stroke="#60A5FA" stroke-width="1.8"/>`;
    }
    s += `<text x="370" y="152" text-anchor="middle" fill="#1E3A8A" font-size="8" font-weight="600" font-family="IBM Plex Mono, monospace">512-d</text>`;

    const fidHi = hi('fid') || hi('aligned_fid');
    s += `<path d="M 382 96 C 402 96, 402 62, 424 62" fill="none" stroke="${fidHi ? '#D94826' : '#1D4ED8'}" stroke-width="${fidHi ? 2 : 1.3}" marker-end="url(#${fidHi ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<path d="M 382 111 L 424 111" fill="none" stroke="${hi('sim') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('sim') ? 2 : 1.3}" marker-end="url(#${hi('sim') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<path d="M 382 126 C 402 126, 402 164, 424 164" fill="none" stroke="${hi('diversity') ? '#D94826' : '#0369A1'}" stroke-width="${hi('diversity') ? 2 : 1.3}" marker-end="url(#${hi('diversity') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;

    // A1: Frechet Distance
    s += `<g class="eval-node" data-explain="fid">`;
    s += `<rect x="428" y="34" width="212" height="52" rx="4" fill="#FFFFFF" stroke="${fidHi ? '#D94826' : '#93C5FD'}" stroke-width="${fidHi ? 2 : 1.2}"/>`;
    s += `<ellipse cx="474" cy="61" rx="32" ry="16" transform="rotate(-12 474 61)" fill="#DBEAFE" fill-opacity="0.65" stroke="#1D4ED8" stroke-width="1.2"/>`;
    s += `<circle cx="474" cy="61" r="2.3" fill="#1D4ED8"/>`;
    s += `<ellipse cx="506" cy="57" rx="26" ry="13" transform="rotate(14 506 57)" fill="#FFEDD5" fill-opacity="0.68" stroke="#D94826" stroke-width="1.2" stroke-dasharray="3,2"/>`;
    s += `<circle cx="506" cy="57" r="2.3" fill="#D94826"/>`;
    s += `<line x1="476" y1="61" x2="504" y2="57" stroke="#0F172A" stroke-width="1.1"/>`;
    s += `<text x="586" y="53" text-anchor="middle" fill="#0F172A" font-size="9.3" font-weight="700" font-family="IBM Plex Sans, sans-serif">Fréchet Distance</text>`;
    s += `<text x="586" y="66" text-anchor="middle" fill="#334155" font-size="7.8" font-family="IBM Plex Mono, monospace">‖μ_g−μ_r‖² + Tr(Σ)</text>`;
    s += `<text x="586" y="78" text-anchor="middle" fill="#64748B" font-size="7.2" font-family="IBM Plex Mono, monospace">penalizes Σ_g → 0 collapse</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="48" x2="668" y2="48" stroke="${hi('fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('fid') ? 2 : 1.2}" marker-end="url(#${hi('fid') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<line x1="640" y1="73" x2="668" y2="73" stroke="${hi('aligned_fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('aligned_fid') ? 2 : 1.2}" marker-end="url(#${hi('aligned_fid') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;

    s += `<g class="eval-node" data-explain="fid">`;
    s += `<rect x="672" y="36" width="260" height="23" rx="11.5" fill="${hi('fid') ? '#1D4ED8' : '#EFF6FF'}" stroke="${hi('fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('fid') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="51" text-anchor="middle" fill="${hi('fid') ? '#FFFFFF' : '#1E3A8A'}" font-size="9" font-weight="700" font-family="IBM Plex Mono, monospace">FID ↓  (Oxford · v23 N=64: 154.2)</text>`;
    s += `</g>`;

    s += `<g class="eval-node" data-explain="aligned_fid">`;
    s += `<rect x="672" y="62" width="260" height="23" rx="11.5" fill="${hi('aligned_fid') ? '#1D4ED8' : '#EFF6FF'}" stroke="${hi('aligned_fid') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('aligned_fid') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="77" text-anchor="middle" fill="${hi('aligned_fid') ? '#FFFFFF' : '#1E3A8A'}" font-size="9" font-weight="700" font-family="IBM Plex Mono, monospace">Aligned FID ↓  (v22: 141.3 · v26: 273.6)</text>`;
    s += `</g>`;

    // A2: Centroid Cosine Similarity
    s += `<g class="eval-node" data-explain="sim">`;
    s += `<rect x="428" y="92" width="212" height="44" rx="4" fill="#FFFFFF" stroke="${hi('sim') ? '#D94826' : '#93C5FD'}" stroke-width="${hi('sim') ? 2 : 1.2}"/>`;
    s += `<circle cx="464" cy="114" r="15" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1" stroke-dasharray="2,2"/>`;
    s += `<line x1="464" y1="114" x2="478" y2="107" stroke="#1D4ED8" stroke-width="1.5"/>`;
    s += `<line x1="464" y1="114" x2="478" y2="119" stroke="#D94826" stroke-width="1.5"/>`;
    s += `<text x="558" y="109" text-anchor="middle" fill="#0F172A" font-size="9.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">Centroid Cosine Sim</text>`;
    s += `<text x="558" y="121" text-anchor="middle" fill="#334155" font-size="7.8" font-family="IBM Plex Mono, monospace">mean cos(ê_i, μ̂_r) · 100%</text>`;
    s += `<text x="558" y="131" text-anchor="middle" fill="#64748B" font-size="7" font-family="IBM Plex Mono, monospace">ignores sample collapse</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="114" x2="668" y2="114" stroke="${hi('sim') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('sim') ? 2 : 1.2}" marker-end="url(#${hi('sim') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<g class="eval-node" data-explain="sim">`;
    s += `<rect x="672" y="102" width="260" height="24" rx="12" fill="${hi('sim') ? '#1D4ED8' : '#EFF6FF'}" stroke="${hi('sim') ? '#D94826' : '#1D4ED8'}" stroke-width="${hi('sim') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="117.5" text-anchor="middle" fill="${hi('sim') ? '#FFFFFF' : '#1E3A8A'}" font-size="9" font-weight="700" font-family="IBM Plex Mono, monospace">Sim % ↑  (v23: 90.2% · v26: 93.4%)</text>`;
    s += `</g>`;

    // A3: Pairwise Diversity
    s += `<g class="eval-node" data-explain="diversity">`;
    s += `<rect x="428" y="142" width="212" height="46" rx="4" fill="#FFFFFF" stroke="${hi('diversity') ? '#D94826' : '#7DD3FC'}" stroke-width="${hi('diversity') ? 2 : 1.2}"/>`;
    // Pairwise scatter dots inside circle (spread vs collapsed)
    s += `<circle cx="464" cy="165" r="15" fill="#F0F9FF" stroke="#0369A1" stroke-width="1"/>`;
    s += `<circle cx="456" cy="158" r="2.2" fill="#0369A1"/>`;
    s += `<circle cx="472" cy="160" r="2.2" fill="#0369A1"/>`;
    s += `<circle cx="460" cy="172" r="2.2" fill="#0369A1"/>`;
    s += `<circle cx="471" cy="171" r="2.2" fill="#0369A1"/>`;
    s += `<line x1="456" y1="158" x2="472" y2="160" stroke="#7DD3FC" stroke-width="0.9"/>`;
    s += `<line x1="456" y1="158" x2="471" y2="171" stroke="#7DD3FC" stroke-width="0.9"/>`;
    s += `<line x1="460" y1="172" x2="472" y2="160" stroke="#7DD3FC" stroke-width="0.9"/>`;
    s += `<text x="558" y="159" text-anchor="middle" fill="#0F172A" font-size="9.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">Pairwise Spread (Diversity)</text>`;
    s += `<text x="558" y="171" text-anchor="middle" fill="#0369A1" font-size="7.8" font-family="IBM Plex Mono, monospace">100 · (1 − mean_{i≠j} cos(ê_i, ê_j))</text>`;
    s += `<text x="558" y="182" text-anchor="middle" fill="#64748B" font-size="7" font-family="IBM Plex Mono, monospace">catches GAN mode collapse directly</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="165" x2="668" y2="165" stroke="${hi('diversity') ? '#D94826' : '#0369A1'}" stroke-width="${hi('diversity') ? 2 : 1.2}" marker-end="url(#${hi('diversity') ? 'ev-arr-amber' : 'ev-arr-blue'})"/>`;
    s += `<g class="eval-node" data-explain="diversity">`;
    s += `<rect x="672" y="153" width="260" height="24" rx="12" fill="${hi('diversity') ? '#0369A1' : '#F0F9FF'}" stroke="${hi('diversity') ? '#D94826' : '#0369A1'}" stroke-width="${hi('diversity') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="168.5" text-anchor="middle" fill="${hi('diversity') ? '#FFFFFF' : '#0C4A6E'}" font-size="8.8" font-weight="700" font-family="IBM Plex Mono, monospace">Diversity ↑  (v23: 13.9% · v26: 0.07%)</text>`;
    s += `</g>`;
    s += `</g>`;

    // BRANCH B: ViT-B/16
    s += `<g opacity="${opB}">`;
    s += `<g class="eval-node" data-explain="vit_persian">`;
    s += `<rect x="198" y="232" width="54" height="54" rx="2" fill="#EDE9FE" stroke="#6D28D9" stroke-width="1.25"/>`;
    for (let k = 1; k < 4; k++) {
      s += `<line x1="${198 + k * 13.5}" y1="232" x2="${198 + k * 13.5}" y2="286" stroke="#A78BFA" stroke-width="0.8"/>`;
      s += `<line x1="198" y1="${232 + k * 13.5}" x2="252" y2="${232 + k * 13.5}" stroke="#A78BFA" stroke-width="0.8"/>`;
    }
    s += `<text x="225" y="295" text-anchor="middle" fill="#4C1D95" font-size="7.6" font-family="IBM Plex Mono, monospace">16×16 Patch</text>`;

    s += `<line x1="252" y1="259" x2="274" y2="259" stroke="#6D28D9" stroke-width="1.35" marker-end="url(#ev-arr-violet)"/>`;

    s += `<rect x="288" y="227" width="136" height="54" rx="3" fill="#DDD6FE" stroke="#6D28D9" stroke-width="1"/>`;
    s += `<rect x="283" y="231" width="136" height="54" rx="3" fill="#EDE9FE" stroke="#6D28D9" stroke-width="1"/>`;
    s += `<rect x="278" y="235" width="136" height="54" rx="3" fill="#F5F3FF" stroke="#6D28D9" stroke-width="1.35"/>`;
    s += `<text x="346" y="254" text-anchor="middle" fill="#4C1D95" font-size="10.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">Frozen ViT-B/16</text>`;
    s += `<text x="346" y="268" text-anchor="middle" fill="#6D28D9" font-size="7.8" font-family="IBM Plex Mono, monospace">dima806/cat_breed_image</text>`;
    s += `<text x="346" y="280" text-anchor="middle" fill="#7C3AED" font-size="7.6" font-family="IBM Plex Mono, monospace">48-class breed classifier</text>`;

    s += `<line x1="424" y1="259" x2="448" y2="259" stroke="${hi('vit_persian') ? '#D94826' : '#6D28D9'}" stroke-width="${hi('vit_persian') ? 2 : 1.35}" marker-end="url(#${hi('vit_persian') ? 'ev-arr-amber' : 'ev-arr-violet'})"/>`;

    s += `<rect x="452" y="230" width="188" height="58" rx="4" fill="#FFFFFF" stroke="${hi('vit_persian') ? '#D94826' : '#C4B5FD'}" stroke-width="${hi('vit_persian') ? 2 : 1.2}"/>`;
    s += `<text x="462" y="245" fill="#4C1D95" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">Persian</text>`;
    s += `<rect x="514" y="237" width="106" height="9" rx="1.5" fill="#7C3AED"/>`;
    s += `<text x="625" y="245" fill="#4C1D95" font-size="7.5" font-weight="700" font-family="IBM Plex Mono, monospace">89.6%</text>`;
    s += `<text x="462" y="260" fill="#64748B" font-size="7.6" font-family="IBM Plex Mono, monospace">Ragdoll</text>`;
    s += `<rect x="514" y="252" width="16" height="7" rx="1.5" fill="#CBD5E1"/>`;
    s += `<text x="462" y="273" fill="#64748B" font-size="7.6" font-family="IBM Plex Mono, monospace">Birman</text>`;
    s += `<rect x="514" y="266" width="10" height="7" rx="1.5" fill="#CBD5E1"/>`;
    s += `<text x="462" y="284" fill="#94A3B8" font-size="7.2" font-family="IBM Plex Mono, monospace">45 other breeds → softmax[31]</text>`;

    s += `<line x1="640" y1="259" x2="668" y2="259" stroke="${hi('vit_persian') ? '#D94826' : '#6D28D9'}" stroke-width="${hi('vit_persian') ? 2 : 1.3}" marker-end="url(#${hi('vit_persian') ? 'ev-arr-amber' : 'ev-arr-violet'})"/>`;

    s += `<rect x="672" y="242" width="260" height="34" rx="17" fill="${hi('vit_persian') ? '#6D28D9' : '#F5F3FF'}" stroke="${hi('vit_persian') ? '#D94826' : '#6D28D9'}" stroke-width="${hi('vit_persian') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="256.5" text-anchor="middle" fill="${hi('vit_persian') ? '#FFFFFF' : '#4C1D95'}" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace">ViT P(Persian) ↑</text>`;
    s += `<text x="802" y="269" text-anchor="middle" fill="${hi('vit_persian') ? '#EDE9FE' : '#6D28D9'}" font-size="7.8" font-family="IBM Plex Mono, monospace">Real 87.6% · v20 89.6% · v23 83.7%</text>`;
    s += `</g>`;
    s += `</g>`;

    // BRANCH C: Pixel Ops
    s += `<g opacity="${opC}">`;
    s += `<rect x="198" y="340" width="66" height="44" rx="3" fill="#D1FAE5" stroke="#047857" stroke-width="1.25"/>`;
    s += `<text x="231" y="359" text-anchor="middle" fill="#064E3B" font-size="9" font-weight="700" font-family="IBM Plex Sans, sans-serif">Pixel Ops</text>`;
    s += `<text x="231" y="372" text-anchor="middle" fill="#047857" font-size="7.6" font-family="IBM Plex Mono, monospace">[0, 1] RGB/Y</text>`;

    s += `<path d="M 264 352 C 282 352, 282 344, 298 344" fill="none" stroke="${hi('lap_var') ? '#D94826' : '#047857'}" stroke-width="${hi('lap_var') ? 2 : 1.25}" marker-end="url(#${hi('lap_var') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;
    s += `<path d="M 264 372 C 282 372, 282 386, 298 386" fill="none" stroke="${hi('ratio_2x2') ? '#D94826' : '#047857'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.25}" marker-end="url(#${hi('ratio_2x2') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;

    s += `<g class="eval-node" data-explain="lap_var">`;
    s += `<rect x="302" y="326" width="338" height="38" rx="4" fill="#FFFFFF" stroke="${hi('lap_var') ? '#D94826' : '#6EE7B7'}" stroke-width="${hi('lap_var') ? 2 : 1.2}"/>`;
    const kVals = ['0','+1','0','+1','-4','+1','0','+1','0'];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const kx = 310 + c * 14, ky = 330 + r * 10;
        const isC = r === 1 && c === 1;
        s += `<rect x="${kx}" y="${ky}" width="13.5" height="9.5" fill="${isC ? '#047857' : '#ECFDF5'}" stroke="#047857" stroke-width="0.6"/>`;
        s += `<text x="${kx + 6.75}" y="${ky + 7.2}" text-anchor="middle" fill="${isC ? '#FFFFFF' : '#064E3B'}" font-size="6.8" font-weight="700" font-family="IBM Plex Mono, monospace">${kVals[r * 3 + c]}</text>`;
      }
    }
    s += `<path d="M 365 346 L 372 336 L 378 354 L 384 333 L 390 356 L 396 338 L 402 351 L 408 344 L 414 347" fill="none" stroke="#047857" stroke-width="1.4"/>`;
    s += `<text x="530" y="342" text-anchor="middle" fill="#0F172A" font-size="9.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">3×3 Laplacian Variance (HF Fur/Whiskers)</text>`;
    s += `<text x="530" y="355" text-anchor="middle" fill="#047857" font-size="7.8" font-family="IBM Plex Mono, monospace">Var(K_lap * Y) · v17: 0.0052 · v20: 0.0141 · v26: 0.0154</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="345" x2="668" y2="345" stroke="${hi('lap_var') ? '#D94826' : '#047857'}" stroke-width="${hi('lap_var') ? 2 : 1.25}" marker-end="url(#${hi('lap_var') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;
    s += `<g class="eval-node" data-explain="lap_var">`;
    s += `<rect x="672" y="331" width="260" height="27" rx="13.5" fill="${hi('lap_var') ? '#047857' : '#ECFDF5'}" stroke="${hi('lap_var') ? '#D94826' : '#047857'}" stroke-width="${hi('lap_var') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="348" text-anchor="middle" fill="${hi('lap_var') ? '#FFFFFF' : '#064E3B'}" font-size="9.3" font-weight="700" font-family="IBM Plex Mono, monospace">Sharpness (lap_var) ↑ · Real 0.0285</text>`;
    s += `</g>`;

    s += `<g class="eval-node" data-explain="ratio_2x2">`;
    s += `<rect x="302" y="369" width="338" height="38" rx="4" fill="#FFFFFF" stroke="${hi('ratio_2x2') ? '#D94826' : '#6EE7B7'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.2}"/>`;
    s += `<rect x="312" y="374" width="28" height="28" fill="#ECFDF5" stroke="#047857" stroke-width="1"/>`;
    s += `<line x1="326" y1="374" x2="326" y2="402" stroke="#D94826" stroke-width="1.8"/>`;
    s += `<line x1="312" y1="388" x2="340" y2="388" stroke="#D94826" stroke-width="1.8"/>`;
    s += `<line x1="319" y1="374" x2="319" y2="402" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<line x1="333" y1="374" x2="333" y2="402" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<line x1="312" y1="381" x2="340" y2="381" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<line x1="312" y1="395" x2="340" y2="395" stroke="#6EE7B7" stroke-width="0.9" stroke-dasharray="2,1"/>`;
    s += `<text x="494" y="385" text-anchor="middle" fill="#0F172A" font-size="9.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">2×2 Staircase Probe &amp; Global Contrast σ</text>`;
    s += `<text x="494" y="398" text-anchor="middle" fill="#047857" font-size="7.8" font-family="IBM Plex Mono, monospace">|Δ_across| / |Δ_within| · v17: 1.20 · v27: 0.98</text>`;
    s += `</g>`;

    s += `<line x1="640" y1="388" x2="668" y2="388" stroke="${hi('ratio_2x2') ? '#D94826' : '#047857'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.25}" marker-end="url(#${hi('ratio_2x2') ? 'ev-arr-amber' : 'ev-arr-green'})"/>`;
    s += `<g class="eval-node" data-explain="ratio_2x2">`;
    s += `<rect x="672" y="374" width="260" height="27" rx="13.5" fill="${hi('ratio_2x2') ? '#047857' : '#ECFDF5'}" stroke="${hi('ratio_2x2') ? '#D94826' : '#047857'}" stroke-width="${hi('ratio_2x2') ? 2 : 1.2}"/>`;
    s += `<text x="802" y="391" text-anchor="middle" fill="${hi('ratio_2x2') ? '#FFFFFF' : '#064E3B'}" font-size="9.3" font-weight="700" font-family="IBM Plex Mono, monospace">2×2 Ratio → 1.00 · contrast_std</text>`;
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
          <div style="font-size:0.78rem;color:var(--ink-2);">Click any branch or metric pill to inspect its formula, blind spots, and real-photo benchmark.</div>
        </div>
        <div class="row" style="gap:0.35rem;">
          <div class="row" id="mx-tabs">${tabsHtml}</div>
          <button class="p-btn" id="mx-close-btn" title="Collapse metrics explainer">Hide ×</button>
        </div>
      </div>

      <svg class="mx-svg" id="eval-pipeline-svg" viewBox="0 0 960 424" preserveAspectRatio="xMidYMid meet">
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
   * PART 2: MODEL ARCHITECTURE DIAGRAMS (ACT 2)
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
   * THE 6 ARCHITECTURE DEFINITIONS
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
        bot:  { title: 'Bottleneck (4×4 Global RF)', shape: '96 → 128 → 128', prec: 'INT8 · Q8.8', ops: '2× Conv3×3 at 4×4 spans the full 32×32 face, aligning eyes, ears, and nose.', buf: 'buf_a / buf_b (4 KB)' },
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
        blk:  { title: 'v6–v11 Residual Block (flags & 1)', shape: 'Conv_a → Conv_b ⊕', prec: 'STE INT8 + Q8.8 QAT', ops: 'Every _b conv adds skip from _a output before ReLU6, stabilizing 2.8M-parameter training.', buf: 'buf_a ↔ buf_b' }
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

        // Valley floor: Bottleneck 4x4 + 4x4 Self-Attention Diamond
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
        esr:   { title: 'ESRGAN386-64 Trunk (v19, BN-Free)', shape: '32×32×64 (5× Scaled-Res)', prec: 'INT8 QAT · Q4.11', ops: '5× BN-free residual blocks scaled by >>2 (×0.25) trained with VGG19 + RaGAN PatchD + FFT HF', buf: 'buf_a / buf_b (reused)' },
        ps2:   { title: 'PixelShuffle 2× Unfolding Prism', shape: '32×32×(4×C) → 64×64×C → 3', prec: 'INT8 · Q4.11', ops: 'Sub-pixel shuffle + 2 HR Conv3×3 + pure-integer Bilinear 2× skip (2×2 ratio 1.20→0.998)', buf: 'buf_sr_in / buf_sr_x' },
        vga:   { title: 'VGA Mode 13h Adaptive DAC', shape: '64×64×3 → 256 6-bit RGB', prec: '6-bit DAC + 2×2 Bayer', ops: '8-level integer median-cut builds custom 256-color fur palette per cat → 0xA0000', buf: 'VGA VRAM (64 KB)' },
        blk:   { title: 'ESRGAN386-64 BN-Free Micro-Block', shape: '64ch → 64ch (×0.25 skip)', prec: 'INT8 × Q4.11', ops: 'Conv3×3 → ReLU6 → Conv3×3 → SAR 2 (>>2) → ⊕ Skip (no BatchNorm)', buf: 'Reuses U-Net pool' }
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

        // Up to 8x8 Dec + 8x8 Attn Diamond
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

        // Curved Bilinear 2x Skip over ESRGAN trunk into ⊕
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
        s += `<text x="598" y="355" fill="#334155" font-size="8.1" font-family="IBM Plex Sans, sans-serif">• PixelShuffle + Bilinear skip cut 2×2 staircasing: 1.202 → 0.998.</text>`;
        s += `<text x="598" y="371" fill="#334155" font-size="8.1" font-family="IBM Plex Sans, sans-serif">• Sharpness lap_var tripled: 0.0052 (v17) → 0.0132 (v19), FID 229.8.</text>`;
        s += `<text x="598" y="387" fill="#64748B" font-size="7.7" font-family="IBM Plex Mono, monospace">• Footprint: 5,659 KB BIN + 1,334 KB buffers = 6.99 MB / 8.00 MB</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 5. v20–v23, v25 — Native 64×64 Space-to-Depth RF ADM-U-Net + NF4-blk36 (9.34M)
     * ----------------------------------------------------------------------- */
    v20: {
      fam: 'v20',
      figNum: 'FIG. 2E',
      title: 'v20–v23, v25 — Native 64×64 RF ADM-U-Net + NF4-blk36 (9.34M) → 128×128',
      summary: '9.34M params in 5.66–6.12 MB (4.22 bpp NF4-blk36) · ~6.65–6.82 MB RAM · 8–25 RF steps · Best Aligned FID64 141.3 (v22) / 143.4 (v23)',
      nodes: {
        s2d:    { title: 'PixelUnshuffle 2×2 (Space-to-Depth)', shape: '64×64×3 → 32×32×12', prec: 'INT16 Boundary (fmt=1)', ops: 'Losslessly folds 64×64 RGB into 32×32×12 for native 64×64 generation at 32×32 spatial cost.', buf: 'WorkV3.x (24 KB)' },
        e1:     { title: 'ADM Encoder 1 (32×32)', shape: '12 → 64 (2× ADM ResBlocks)', prec: 'NF4-blk36 (4.22 bpp)', ops: 'GroupNorm(isqrt64) + SiLU 513-LUT + NF4 Conv3×3 + AdaGN(1+γ,β) + unclamped skip', buf: 'WorkV3.s1 (128 KB)' },
        e2:     { title: 'ADM Encoder 2 (16×16)', shape: '64 → 128 (2× ADM ResBlocks)', prec: 'NF4-blk36 (4.22 bpp)', ops: 'AvgPool 2×2 + 2× NF4 ADM ResBlocks (on-the-fly nibble unpack to w_tmp)', buf: 'WorkV3.s2 (64 KB)' },
        e3:     { title: 'ADM Encoder 3 + 4H MHSA (8×8)', shape: '128 → 224 + 4H MHSA', prec: 'NF4-blk36 + INT8 Attn', ops: '2× ADM ResBlocks + 4-Head MHSA (d_attn=128 = 4×32, 64 tokens, single-div EXP_LUT)', buf: 'WorkV3.s3 (28 KB)' },
        bot:    { title: 'Bottleneck 4×4 + 4-Head MHSA', shape: '224 → 352 + 4H MHSA', prec: 'NF4-blk36 + INT8 Attn', ops: 'ResBlock → 4-Head MHSA (16 tokens, 4×32) → ResBlock; global symmetry & coat coherence', buf: 'WorkV3.pool (640 KB)' },
        d3:     { title: 'ADM Decoder 3 + 4H MHSA (8×8)', shape: '(352+224) → 224 + 4H MHSA', prec: 'NF4-blk36 + INT8 Attn', ops: 'Bilinear 2× ↑ + Concat s3 + 2× ADM ResBlocks + 4H MHSA', buf: 'WorkV3.pool' },
        d2:     { title: 'ADM Decoder 2 (16×16)', shape: '(224+128) → 128', prec: 'NF4-blk36 (4.22 bpp)', ops: 'Bilinear 2× ↑ + Concat s2 + 2× ADM ResBlocks with AdaGN modulation', buf: 'WorkV3.pool' },
        d1:     { title: 'ADM Decoder 1 + INT16 Out (32×32)', shape: '(128+64) → 64 → 12', prec: 'NF4 + INT16 Out (fmt=1)', ops: 'Bilinear 2× ↑ + Concat s1 + OutGN + SiLU + INT16 Conv3×3 → velocity v_θ(x_t, t)', buf: 'WorkV3.v1 / v2 (48 KB)' },
        ps2:    { title: 'RF ODE Solver + PixelShuffle 2×2', shape: '32×32×12 → 64×64×3', prec: 'Q4.11 / INT16', ops: '25-step Heun ODE (v20–v22), 8-step CFG-baked Euler distillation (v23, 10.6× fewer NFEs), or Autoguidance (v25) → Unfold 64×64 RGB', buf: 'WorkV3.x_tmp (24 KB)' },
        esr128: { title: 'Late-PixelShuffle ESRGAN128 / Streamed Refiner', shape: '64×64×3 → 128×128×3', prec: 'INT8 (flags_v3 & 1 / 4)', ops: '32ch×3 LateESRGAN128 in v21–v23, or disk-streamed 64ch×8 refiner (301 KB) in v25 after freeing Stage-1 U-Net.', buf: 'WorkV3.pool (reused)' },
        cond:   { title: 'Live AdaGN Conditioning Rail (t + Class/Coat)', shape: 't_sin(64) → MLP(128) + emb → 2·C', prec: 'INT8 MLP · Q4.11', ops: 'Time MLP + 8-class coat embedding (Any/White/Ginger/Silver/Black/Calico) injects (1+γ)·GN(x)+β into every ResBlock', buf: 'Stack (2 KB)' },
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
        s += `<text x="686" y="339" fill="#78350F" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">PARADIGM 1 · PIXEL RECTIFIED FLOW</text>`;
        s += `<text x="686" y="356" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• 9.34M params in 5.66 MB (2× capacity in 8 MB).</text>`;
        s += `<text x="686" y="371" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• v23: 8-step distilled RF (0.42s C, 3.27s WASM).</text>`;
        s += `<text x="686" y="386" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• Healthy spread: 13.9–20.3% ResNet18 Diversity.</text>`;
        s += `<text x="686" y="402" fill="#B45309" font-size="7.6" font-weight="600" font-family="IBM Plex Mono, monospace">v23: Aligned FID64 143.4 · Sim 90.2% · Div 13.9%</text>`;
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
        z:      { title: 'Latent Noise Tensor z_t (16×16×4)', shape: '16×16×4 (1,024 ints)', prec: 'Q4.11 INT16', ops: '16× fewer spatial positions than 64×64×3. Runs RF ODE in bounded 4-channel VAE latent space.', buf: 'z_buf (4 KB)' },
        patch:  { title: '2×2 Patchify + Sinusoidal PosEmb', shape: '16×16×4 → 64×16 → 64×192', prec: 'INT16 Boundary (fmt=1)', ops: 'PixelUnshuffle 2×2 turns 16×16×4 into N=64 tokens × 16ch, projected to d=192 + pos_emb_q11.', buf: 'tok_a (24 KB)' },
        adaln:  { title: 'AdaLN-Single Global Conditioning Rail', shape: 't_sin(64)→MLP(192)+class → 6×192', prec: 'INT8 MLP · Q4.11', ops: 'PixArt-style shared AdaLN-Single computes global (β₁,γ₁,α₁,β₂,γ₂,α₂) once per step + per-block bias.', buf: 'adaln_buf (2.3 KB)' },
        dit:    { title: '11× Isometric DiT Transformer Blocks', shape: 'N=64 tokens, d=192, 3H, MLP=768', prec: 'INT8 / NF4 · GELU LUT', ops: 'Each block: RMSNorm(isqrt64) → AdaLN → 3-Head MHSA (3×64) → ×α₁ ⊕ → RMSNorm → AdaLN → GELU(513-LUT) MLP → ×α₂ ⊕', buf: 'tok_a / tok_b (48 KB)' },
        unp:    { title: 'Final AdaLN + Unpatchify + RF Heun ODE', shape: '64×192 → 64×16 → 16×16×4', prec: 'INT16 Boundary (fmt=1)', ops: 'Final RMSNorm + 2·d AdaLN + INT16 projection → velocity v_θ(z_t, t) → Heun ODE step in latent space.', buf: 'z_buf / v_buf (12 KB)' },
        vae16:  { title: 'f=4 GAN-VAE Stage 1 (16×16)', shape: '16×16×4 → 16×16×112', prec: 'INT16 In + INT8 Res', ops: 'dec_in (INT16) + 2× VAEResBlock (GroupNorm + SiLU LUT + Conv3×3) @ 16×16', buf: 'g_pool (375 KB)' },
        vae32:  { title: 'f=4 GAN-VAE Stage 2 (32×32)', shape: '16²×112 → Bilinear 2× → 32²×64', prec: 'INT8 Conv · Q4.11', ops: 'Pure-integer Bilinear 2× upsampling + 2× VAEResBlock (112→64ch)', buf: 'g_pool (reused)' },
        vae64:  { title: 'f=4 GAN-VAE Stage 3 (64×64 RGB)', shape: '32²×64 → Bilinear 2× → 64²×32 → 3', prec: 'INT8 + INT16 Out', ops: 'Bilinear 2× + VAEResBlocks (64→32) + OutGN + SiLU + INT16 OutConv → 64×64 RGB.', buf: 'g_pool (375 KB peak)' },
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

        // 11x Stacked Isometric DiT Transformer Blocks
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

        // Handoff to Stage 2: f=4 GAN-VAE Isometric Expanding Pyramid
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
        s += `<text x="686" y="339" fill="#4C1D95" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">PARADIGM 2 · LATENT DiT + f=4 VAE</text>`;
        s += `<text x="686" y="356" fill="#2E1065" font-size="8" font-family="IBM Plex Sans, sans-serif">• N=64 tokens → 64×64 attention matrix per block.</text>`;
        s += `<text x="686" y="371" fill="#2E1065" font-size="8" font-family="IBM Plex Sans, sans-serif">• Quant parity: +3.2 FID vs FP32 (5.73 MB INT8).</text>`;
        s += `<text x="686" y="386" fill="#2E1065" font-size="8" font-family="IBM Plex Sans, sans-serif">• Needs more data than 2.2K cats (FID64 434.1).</text>`;
        s += `<text x="686" y="402" fill="#6D28D9" font-size="7.6" font-weight="600" font-family="IBM Plex Mono, monospace">v24: FID64 434.1 · Sim 68.7% · Div 17.0%</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 7. v26 — Single-Pass 128×128 Pure-Integer R3GAN / StyleGAN (version=5)
     * ----------------------------------------------------------------------- */
    v26: {
      fam: 'v26',
      figNum: 'FIG. 2G',
      title: 'v26 — Single-Pass 128×128 Pure-Integer R3GAN / StyleGAN (PERSIAN.BIN v5)',
      summary: '9.54M params · 6.00 MB BIN (version=5) · ~6.80 MB RAM · 1 forward pass (0.17s C / 0.95s WASM) · Sim 93.4%, Diversity 0.07%',
      nodes: {
        map:    { title: 'Mapping Network (z=128 → w=256)', shape: 'z(128) + class_emb → 4× FC → w_silu(256)', prec: 'INT8 FC · Q4.11 SiLU', ops: 'Irwin-Hall Gaussian z + 8-class coat embedding through 4-layer mapping MLP + w_avg truncation (ψ) + SiLU LUT.', buf: 'w_cur / w_silu (1 KB)' },
        rail:   { title: 'Style Modulation Rail w_silu → AdaProj', shape: 'w_silu(256) → 2·C [shift, scale]', prec: 'INT8 1×1 · Q4.11', ops: 'Injects per-block (1+scale)·ChRMSNorm(h)+shift into all 11 StyleResBlocks across stages 4²..128².', buf: 'Stack (1.2 KB)' },
        s4:     { title: 'Stage 0 — Learned 4×4 Constant + 2× StyleRes', shape: '4×4×320 (2× NF4 blocks)', prec: 'NF4-blk36 (4.22 bpp)', ops: 'Starts from learned const_4x4_q11 tensor (320×16 int16) + 2× Channel-RMSNorm StyleResBlocks.', buf: 'WorkV5.pool (10 KB)' },
        s8:     { title: 'Stage 1 — 8×8 Synthesis (up_proj + Bilinear 2×)', shape: '4²×320 → 1×1→256 → ↑2B → 8²×256', prec: 'NF4-blk36 (4.22 bpp)', ops: '1×1 up_proj before Bilinear 2× cuts upsample MACs 4×; followed by 2× NF4 StyleResBlocks.', buf: 'WorkV5.pool (32 KB)' },
        s16:    { title: 'Stage 2 — 16×16 Synthesis (2× StyleRes)', shape: '8²×256 → 1×1→192 → ↑2B → 16²×192', prec: 'NF4-blk36 (4.22 bpp)', ops: 'Last NF4 stage (s≤2); establishes global Persian eye, nose, and ear layout in one forward pass.', buf: 'WorkV5.pool (96 KB)' },
        s32:    { title: 'Stage 3 — 32×32 Synthesis (2× INT8 StyleRes)', shape: '16²×192 → 1×1→128 → ↑2B → 32²×128', prec: 'INT8 Conv · Q4.11', ops: 'Full-frame INT8 StyleResBlocks (256 KB tensor fits directly inside the 1,024 KB pool).', buf: 'WorkV5.pool (256 KB)' },
        s64:    { title: 'Stage 4 — Overlap Strip-Tiled 64×64 (2× StyleRes)', shape: '32²×128 → 1×1→64 → Strip ↑2B → 64²×64', prec: 'INT8 · Halo=4 strips', ops: 'Per-pixel Channel-RMSNorm has zero cross-pixel statistics, so horizontal strips with halo=4 match full-frame bit-for-bit inside 1,024 KB.', buf: 'WorkV5.pool (512 KB dst)' },
        s128:   { title: 'Stage 5 — Overlap Strip-Tiled 128×128 + INT16 to_rgb', shape: '64²×64 → 1×1→32 → Strip ↑2B → 128²×3', prec: 'INT8 + INT16 to_rgb', ops: '1× StyleResBlock (halo=3) + out_norm + SiLU + INT16 Conv3×3 to_rgb streamed strip-by-strip to final 128×128 RGB.', buf: 'WorkV5.pool (1,024 KB cap)' },
        blk:    { title: 'StyleResBlockV5 (persian_v5.h)', shape: 'C → C (Channel-RMSNorm + Ada)', prec: 'NF4 (s≤2) / INT8 (s≥3)', ops: 'ChRMSNorm(isqrt64) → SiLU → Conv3×3 → ChRMSNorm → (1+scale)·h+shift → SiLU → Conv3×3 ⊕ x.', buf: 'w_tmp (12 KB unpack)' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="430" fill="#FFFFFF"/>`;
        s += `<text x="18" y="20" fill="#0F172A" font-size="9.6" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2G · v26 SINGLE-PASS 128×128 R3GAN / STYLEGAN (9.54M · PERSIAN.BIN v5)</text>`;
        s += precisionLegend([
          { pal: 'cond', lbl: 'Mapping w' },
          { pal: 'nf4', lbl: 'NF4 (4–16²)' },
          { pal: 'int8', lbl: 'INT8 (32–128²)' },
          { pal: 'gan', lbl: 'Strip-Tiled' },
          { pal: 'int16', lbl: 'INT16 RGB' }
        ]);

        // Top Style Modulation Rail (z -> Mapping MLP -> w_silu)
        s += condRail({
          id: 'rail', pillX: 18, pillW: 214, y: 49, railEndX: 840,
          label: 'w_silu (256-d) → AdaProj(shift, scale)',
          drops: [{ x: 256, yEnd: 158 }, { x: 362, yEnd: 146 }, { x: 472, yEnd: 132 }, { x: 582, yEnd: 118 }, { x: 706, yEnd: 102 }, { x: 830, yEnd: 88 }]
        }, uid);

        // Mapping Network box (left)
        s += `<g class="arx-node" data-nid="map">`;
        s += `<rect class="arx-shape" x="20" y="96" width="146" height="106" rx="4" fill="#FFF7ED" stroke="#C2410C" stroke-width="1.3"/>`;
        s += `<text x="93" y="116" text-anchor="middle" fill="#7C2D12" font-size="9.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">Mapping MLP (4×)</text>`;
        s += `<text x="93" y="132" text-anchor="middle" fill="#C2410C" font-size="7.8" font-family="IBM Plex Mono, monospace">z(128) + coat[0..7]</text>`;
        s += `<text x="93" y="147" text-anchor="middle" fill="#9A3412" font-size="7.6" font-family="IBM Plex Mono, monospace">4× INT8 FC → w(256)</text>`;
        s += `<text x="93" y="162" text-anchor="middle" fill="#9A3412" font-size="7.6" font-family="IBM Plex Mono, monospace">lerp(w_avg, w, ψ)</text>`;
        s += `<text x="93" y="177" text-anchor="middle" fill="#7C2D12" font-size="7.5" font-weight="700" font-family="IBM Plex Mono, monospace">→ SiLU → w_silu</text>`;
        s += `<text x="93" y="193" text-anchor="middle" fill="#64748B" font-size="7.2" font-family="IBM Plex Mono, monospace">1 pass · 0 ODE loops</text>`;
        s += `</g>`;
        // Up arrow from Mapping MLP into style rail
        s += `<line x1="93" y1="96" x2="93" y2="62" stroke="#C2410C" stroke-width="1.3" marker-end="url(#arx-arr-cond-${uid})"/>`;

        // Strip-tiling zone container around 64² and 128²
        s += `<rect x="652" y="66" width="244" height="236" rx="4" fill="#F5FDF9" stroke="#047857" stroke-width="1.2" stroke-dasharray="4,3"/>`;
        s += `<text x="774" y="81" text-anchor="middle" fill="#047857" font-size="7.6" font-weight="700" font-family="IBM Plex Mono, monospace">OVERLAP STRIP-TILED (≤ 1,024 KB POOL)</text>`;

        // Progressive Synthesis Pyramid: 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> RGB
        s += isoSlab({ id: 's4', cx: 256, cy: 196, w: 36, h: 30, pal: 'nf4', topLbl: '4×4', botLbl: 'Const + 2×', botSub: '320ch · NF4', badge: '2×' });
        s += trapezoidOp({ id: 's8', cx: 310, cy: 192, w: 20, hLeft: 26, hRight: 38, pal: 'nf4', glyph: '↑2' });
        s += isoSlab({ id: 's8', cx: 362, cy: 190, w: 32, h: 42, pal: 'nf4', topLbl: '8×8', botLbl: 'Stage 1', botSub: '256ch · NF4', badge: '2×' });
        s += trapezoidOp({ id: 's16', cx: 416, cy: 186, w: 20, hLeft: 38, hRight: 52, pal: 'nf4', glyph: '↑2' });
        s += isoSlab({ id: 's16', cx: 472, cy: 184, w: 28, h: 56, pal: 'nf4', topLbl: '16×16', botLbl: 'Stage 2', botSub: '192ch · NF4', badge: '2×' });
        s += trapezoidOp({ id: 's32', cx: 526, cy: 180, w: 20, hLeft: 52, hRight: 68, pal: 'int8', glyph: '↑2' });
        s += isoSlab({ id: 's32', cx: 582, cy: 178, w: 26, h: 72, pal: 'int8', topLbl: '32×32', botLbl: 'Stage 3', botSub: '128ch · INT8', badge: '2×' });

        s += arrow(608, 178, 668, 178, uid, '#047857', `arx-arr-gan-${uid}`);
        s += isoSlab({ id: 's64', cx: 706, cy: 178, w: 24, h: 90, pal: 'gan', topLbl: '64×64', botLbl: 'Strip 64²', botSub: '64ch · halo=4', badge: '2×' });
        s += trapezoidOp({ id: 's128', cx: 766, cy: 178, w: 22, hLeft: 80, hRight: 106, pal: 'gan', glyph: '↑2S' });
        s += isoSlab({ id: 's128', cx: 830, cy: 178, w: 22, h: 112, pal: 'gan', topLbl: '128×128', botLbl: 'Strip 128²', botSub: '32ch · halo=3', badge: '1×' });

        s += arrow(856, 178, 906, 178, uid);
        s += isoSlab({ id: 's128', cx: 936, cy: 178, w: 14, h: 118, pal: 'int16', topLbl: '128²', botLbl: 'to_rgb', botSub: 'INT16 · 1×' });

        // Micro-block inset
        s += microBlockInset({
          id: 'blk', x: 20, y: 318, w: 632, h: 96, hasResidual: true,
          title: 'ZOOM: StyleResBlockV5 (ZERO CROSS-PIXEL NORM → EXACT STRIP TILING)', titleW: 368,
          steps: [
            { t: 'Ch-RMSNorm', s: 'per-pixel √', pal: 'int16' },
            { t: 'SiLU LUT', s: '513-pt Q4.11', pal: 'int16' },
            { t: 'Conv 3×3', s: 'NF4 / INT8', pal: 'nf4' },
            { t: 'Ch-RMSNorm', s: 'per-pixel √', pal: 'int16' },
            { t: 'Ada(w_silu)', s: '(1+s)·h+b', pal: 'cond' },
            { t: 'SiLU+Conv3', s: 'NF4 / INT8', pal: 'nf4' }
          ],
          footnote: '1×1 up_proj before Bilinear 2× halves channel count early · PyTorch QAT vs C RMSE = 0.50/255'
        }, uid);

        // Paradigm 3 summary + mode collapse diagnostic card
        s += `<rect x="668" y="318" width="296" height="96" rx="4" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.15"/>`;
        s += `<text x="682" y="337" fill="#78350F" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">PARADIGM 3 · 1-PASS GAN &amp; COLLAPSE</text>`;
        s += `<text x="682" y="354" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• Fastest 128² model: 0.17s native C / 0.95s WASM.</text>`;
        s += `<text x="682" y="369" fill="#451A03" font-size="8" font-family="IBM Plex Sans, sans-serif">• Sharpest 128² fur (lap=0.0154, 2×2=1.028).</text>`;
        s += `<text x="682" y="384" fill="#9A3412" font-size="8" font-weight="600" font-family="IBM Plex Sans, sans-serif">• Mode collapsed: 93.4% Sim but 0.07% Diversity.</text>`;
        s += `<text x="682" y="401" fill="#B45309" font-size="7.5" font-weight="600" font-family="IBM Plex Mono, monospace">v26: Aligned FID64 273.6 · Sim 93.4% · Div 0.07%</text>`;
        return s;
      }
    },

    /* -----------------------------------------------------------------------
     * 8. v27 — 16×16 MaskGIT Transformer + f=8 VQGAN 128×128 (version=6)
     * ----------------------------------------------------------------------- */
    v27: {
      fam: 'v27',
      figNum: 'FIG. 2H',
      title: 'v27 — 16×16 MaskGIT Transformer + f=8 VQGAN 128×128 (PERSIAN.BIN v6)',
      summary: '5.19M params · 5.42 MB BIN (version=6) · ~6.44 MB RAM · 8 parallel unmask rounds · 512/512 VQ codes · 1.35s native C',
      nodes: {
        grid:   { title: '16×16 Discrete Token Canvas (N=256)', shape: '256 × [MASK] → code IDs ∈ [0..511]', prec: 'INT16 Q4.11 emb', ops: 'Starts with 256 [MASK] tokens (ID=512). Each position sums tok_emb[id] + pos_emb[n] + class_emb[coat].', buf: 'WorkV6.tokens (1 KB)' },
        tf:     { title: '10× Bidirectional MaskGIT Transformer Blocks', shape: 'N=256 tokens · d=192 · 3H · MLP=768', prec: 'INT8 Conv1×1 · GELU LUT', ops: 'Pre-RMSNorm(isqrt64) → 3-Head MHSA (256×256 via EXP_LUT) → ⊕ → Pre-RMSNorm → GELU(513-LUT) MLP → ⊕.', buf: 'WorkV6.pool (96 KB tok)' },
        unmask: { title: 'LM Head + Cosine Parallel Unmasking (8 Rounds)', shape: '256×192 → 256×512 logits → Top-k', prec: 'INT8 LM Head · EXP_LUT', ops: 'Scores all 512 VQ codes with CFG, samples via EXP_LUT top-k, and locks the most confident tokens per cosine schedule.', buf: 'WorkV6.pool (256 KB logits)' },
        cb:     { title: 'EMA Vector Quantizer Codebook Lookup', shape: '512 codes × 32-d (512/512 active)', prec: 'Q4.11 INT16 LUT (32 KB)', ops: 'Replaces each discrete 16×16 token ID with its 32-channel Q4.11 embedding vector (dead-code revival ensured 100% usage).', buf: 'PERSIAN.BIN ROM' },
        vq16:   { title: 'f=8 VQGAN Stage 1–3 (16² → 32² → 64²)', shape: '32 → 128 (16²) → 64 (32²) → 32 (64²)', prec: 'INT8 RMSResBlockV6', ops: 'Channel-RMSNorm + SiLU + Conv3×3 residual blocks with pure-integer Bilinear 2× upsampling.', buf: 'WorkV6.pool (512 KB)' },
        vq128:  { title: 'f=8 VQGAN Strip-Tiled 128×128 Output', shape: '64²×32 → Strip ↑2B → 128²×32 → 3 RGB', prec: 'INT8 + INT16 dec_out', ops: 'Halo=3 horizontal strips (≤16 rows/strip) decode 128×128 RGB inside the 1,024 KB static pool with zero seam error (2×2=0.979).', buf: 'WorkV6.pool (1,024 KB cap)' },
        blk:    { title: 'MaskBlockV6 (persian_v6.h)', shape: 'N=256 × d=192 (3H MHSA + 4× MLP)', prec: 'INT8 · isqrt64 · LUTs', ops: 'All 10 blocks are pure INT8 1×1 projections with exact integer RMSNorm, EXP_LUT softmax, and 513-entry GELU LUT.', buf: 'tok_a ↔ tok_b (96 KB)' }
      },
      render: (uid) => {
        let s = svgDefs(uid);
        s += `<rect width="980" height="430" fill="#FFFFFF"/>`;
        s += `<text x="18" y="20" fill="#0F172A" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace">FIG. 2H · v27 MASKGIT 16×16 TRANSFORMER + f=8 VQGAN 128×128 (5.19M · PERSIAN.BIN v6)</text>`;
        s += precisionLegend([
          { pal: 'cond', lbl: 'Discrete IDs' },
          { pal: 'attn', lbl: '10× MaskGIT' },
          { pal: 'int16', lbl: '512 Codebook' },
          { pal: 'gan', lbl: 'f=8 VQGAN' }
        ]);

        // Stage containers
        s += `<rect x="16" y="34" width="516" height="270" rx="4" fill="#FAF8FF" stroke="#C4B5FD" stroke-width="1.15" stroke-dasharray="4,3"/>`;
        s += `<text x="26" y="49" fill="#4C1D95" font-size="8.3" font-weight="700" font-family="IBM Plex Mono, monospace">STAGE 1 · 10-BLOCK MASKGIT TRANSFORMER (N=256 · 8 UNMASK ROUNDS)</text>`;

        s += `<rect x="546" y="34" width="418" height="270" rx="4" fill="#F5FDF9" stroke="#6EE7B7" stroke-width="1.15" stroke-dasharray="4,3"/>`;
        s += `<text x="556" y="49" fill="#047857" font-size="8.3" font-weight="700" font-family="IBM Plex Mono, monospace">STAGE 2 · 564 KB f=8 VQGAN DECODER (16² → 128² · 1 PASS)</text>`;

        // 16x16 Token Grid (partially unmasked visual)
        s += `<g class="arx-node" data-nid="grid">`;
        s += `<rect class="arx-shape" x="30" y="94" width="96" height="96" rx="4" fill="#FFF7ED" stroke="#C2410C" stroke-width="1.3"/>`;
        const unmaskedCells = new Set([0, 3, 5, 6, 9, 10, 12, 15]);
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            const on = unmaskedCells.has(r * 4 + c);
            s += `<rect x="${38 + c * 20.5}" y="${102 + r * 20.5}" width="17" height="17" rx="1.5" fill="${on ? '#FDBA74' : '#E2E8F0'}" stroke="${on ? '#C2410C' : '#94A3B8'}" stroke-width="0.8"/>`;
            s += `<text x="${46.5 + c * 20.5}" y="${113.5 + r * 20.5}" text-anchor="middle" fill="${on ? '#7C2D12' : '#64748B'}" font-size="6.2" font-weight="700" font-family="IBM Plex Mono, monospace">${on ? 'ID' : '[M]'}</text>`;
          }
        }
        s += `<text x="78" y="84" text-anchor="middle" fill="#0F172A" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">16×16 Tokens</text>`;
        s += `<text x="78" y="205" text-anchor="middle" fill="#7C2D12" font-size="8" font-weight="700" font-family="IBM Plex Sans, sans-serif">256 × [MASK]</text>`;
        s += `<text x="78" y="217" text-anchor="middle" fill="#64748B" font-size="7.3" font-family="IBM Plex Mono, monospace">+ pos + coat emb</text>`;
        s += `</g>`;

        s += arrow(128, 142, 162, 142, uid);

        // 10x Stacked MaskGIT Transformer Blocks
        s += `<g class="arx-node" data-nid="tf">`;
        [24, 16, 8, 0].forEach((off, idx) => {
          const isFront = idx === 3;
          const bx = 170 + off, by = 104 - off * 0.65;
          s += `<rect class="arx-shape" x="${bx}" y="${by}" width="156" height="96" rx="4" fill="${isFront ? '#EDE9FE' : (idx === 2 ? '#DDD6FE' : '#C4B5FD')}" stroke="#6D28D9" stroke-width="${isFront ? 1.5 : 1}"/>`;
        });
        s += `<text x="248" y="124" text-anchor="middle" fill="#4C1D95" font-size="10.2" font-weight="700" font-family="IBM Plex Sans, sans-serif">10× MaskGIT Blocks</text>`;
        s += `<rect x="184" y="132" width="128" height="22" rx="3" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1"/>`;
        s += `<text x="248" y="146" text-anchor="middle" fill="#5B21B6" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">3H MHSA (N=256 · d=192)</text>`;
        s += `<rect x="184" y="160" width="128" height="22" rx="3" fill="#F5F3FF" stroke="#7C3AED" stroke-width="1"/>`;
        s += `<text x="248" y="174" text-anchor="middle" fill="#5B21B6" font-size="8" font-weight="700" font-family="IBM Plex Mono, monospace">GELU MLP (192→768)</text>`;
        s += `<text x="248" y="194" text-anchor="middle" fill="#6D28D9" font-size="7.4" font-family="IBM Plex Mono, monospace">Pre-RMSNorm · INT8 1×1</text>`;
        s += `</g>`;

        s += arrow(352, 146, 384, 146, uid);

        // LM Head + Cosine Unmask sampler
        s += `<g class="arx-node" data-nid="unmask">`;
        s += `<rect class="arx-shape" x="388" y="102" width="126" height="90" rx="4" fill="#EDE9FE" stroke="#6D28D9" stroke-width="1.3"/>`;
        s += `<text x="451" y="122" text-anchor="middle" fill="#4C1D95" font-size="9" font-weight="700" font-family="IBM Plex Sans, sans-serif">LM Head + Unmask</text>`;
        s += `<text x="451" y="138" text-anchor="middle" fill="#5B21B6" font-size="7.8" font-family="IBM Plex Mono, monospace">192 → 512 logits</text>`;
        s += `<text x="451" y="152" text-anchor="middle" fill="#5B21B6" font-size="7.8" font-family="IBM Plex Mono, monospace">CFG + EXP_LUT top-k</text>`;
        s += `<text x="451" y="166" text-anchor="middle" fill="#6D28D9" font-size="7.5" font-family="IBM Plex Mono, monospace">Cosine schedule:</text>`;
        s += `<text x="451" y="180" text-anchor="middle" fill="#4C1D95" font-size="7.5" font-weight="700" font-family="IBM Plex Mono, monospace">lock top-conf tokens</text>`;
        s += `</g>`;

        // Feedback loop: 8 cosine unmasking rounds
        s += `<path d="M 451,196 C 451,274 78,274 78,226" fill="none" stroke="#6D28D9" stroke-width="1.25" stroke-dasharray="4,3" marker-end="url(#arx-arr-${uid})"/>`;
        s += `<rect x="176" y="254" width="184" height="14" rx="2" fill="#FFFFFF" opacity="0.95"/>`;
        s += `<text x="268" y="264" text-anchor="middle" fill="#6D28D9" font-size="7.6" font-weight="700" font-family="IBM Plex Mono, monospace">8 Parallel Cosine Unmask Rounds (256)</text>`;

        // Handoff to Stage 2: Codebook LUT -> f=8 VQGAN Pyramid
        s += arrow(514, 146, 560, 146, uid, '#047857', `arx-arr-gan-${uid}`);

        s += `<g class="arx-node" data-nid="cb">`;
        s += `<rect class="arx-shape" x="564" y="114" width="62" height="66" rx="3" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.25"/>`;
        s += `<text x="595" y="136" text-anchor="middle" fill="#1E3A8A" font-size="8.4" font-weight="700" font-family="IBM Plex Sans, sans-serif">Codebook</text>`;
        s += `<text x="595" y="150" text-anchor="middle" fill="#1D4ED8" font-size="7.6" font-family="IBM Plex Mono, monospace">512 × 32d</text>`;
        s += `<text x="595" y="164" text-anchor="middle" fill="#3B82F6" font-size="7.2" font-family="IBM Plex Mono, monospace">512/512</text>`;
        s += `<text x="595" y="194" text-anchor="middle" fill="#1E3A8A" font-size="7.4" font-family="IBM Plex Mono, monospace">Q4.11 LUT</text>`;
        s += `</g>`;

        s += arrow(626, 146, 650, 146, uid, '#047857', `arx-arr-gan-${uid}`);
        s += isoSlab({ id: 'vq16', cx: 672, cy: 148, w: 26, h: 44, pal: 'gan', topLbl: '16²', botLbl: 'VQ L0', botSub: '128ch' });
        s += trapezoidOp({ id: 'vq16', cx: 716, cy: 148, w: 20, hLeft: 40, hRight: 58, pal: 'gan', glyph: '↑2' });
        s += isoSlab({ id: 'vq16', cx: 754, cy: 148, w: 24, h: 64, pal: 'gan', topLbl: '32²', botLbl: 'VQ L1', botSub: '64ch' });
        s += trapezoidOp({ id: 'vq16', cx: 794, cy: 148, w: 20, hLeft: 58, hRight: 78, pal: 'gan', glyph: '↑2' });
        s += isoSlab({ id: 'vq16', cx: 830, cy: 148, w: 20, h: 84, pal: 'gan', topLbl: '64²', botLbl: 'VQ L2', botSub: '32ch' });
        s += trapezoidOp({ id: 'vq128', cx: 870, cy: 148, w: 20, hLeft: 78, hRight: 102, pal: 'gan', glyph: '↑S' });
        s += isoSlab({ id: 'vq128', cx: 916, cy: 148, w: 20, h: 112, pal: 'int16', topLbl: '128²', botLbl: 'Strip Out', botSub: '32→3 RGB', badge: 'h=3' });

        // Micro-block inset
        s += microBlockInset({
          id: 'blk', x: 20, y: 318, w: 632, h: 96, hasResidual: true,
          title: 'ZOOM: MaskBlockV6 + f=8 VQGAN STRIP DECODER (persian_v6.h)', titleW: 344,
          steps: [
            { t: 'RMSNorm', s: 'isqrt64', pal: 'int16' },
            { t: '3H MHSA', s: '256t·EXP_LUT', pal: 'attn' },
            { t: '⊕ Skip', s: 'Q4.11', pal: 'int16' },
            { t: 'RMSNorm', s: 'isqrt64', pal: 'int16' },
            { t: 'GELU MLP', s: '192→768→192', pal: 'attn' },
            { t: 'VQ Strip', s: 'halo=3 128²', pal: 'gan' }
          ],
          footnote: 'No continuous noise ODE · Discrete token unmasking + 564 KB Channel-RMSNorm VQGAN decoder'
        }, uid);

        // Paradigm 4 summary card
        s += `<rect x="668" y="318" width="296" height="96" rx="4" fill="#F5FDF9" stroke="#10B981" stroke-width="1.15"/>`;
        s += `<text x="682" y="337" fill="#064E3B" font-size="8.4" font-weight="700" font-family="IBM Plex Mono, monospace">PARADIGM 4 · DISCRETE MASKGIT + VQGAN</text>`;
        s += `<text x="682" y="354" fill="#065F46" font-size="8" font-family="IBM Plex Sans, sans-serif">• All 512/512 VQ codes active; zero 2×2 grid (0.979).</text>`;
        s += `<text x="682" y="369" fill="#065F46" font-size="8" font-family="IBM Plex Sans, sans-serif">• 8 unmask passes in 1.35s C (5.42 MB INT8).</text>`;
        s += `<text x="682" y="384" fill="#065F46" font-size="8" font-family="IBM Plex Sans, sans-serif">• Avoids GAN collapse (Div 5.1–6.0% vs v26 0.07%).</text>`;
        s += `<text x="682" y="401" fill="#047857" font-size="7.5" font-weight="600" font-family="IBM Plex Mono, monospace">v27: Aligned FID64 194.8 · Sim 92.3% · Div 5.1%</text>`;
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
    if (n === 24) return 'v24';
    if (n === 26) return 'v26';
    if (n >= 27) return 'v27';
    return 'v20';
  }

  function renderArchFigure(svgEl, captionEl, summaryEl, fam) {
    const fig = ARCH_FIGURES[fam] || ARCH_FIGURES.v20;
    if (summaryEl) summaryEl.textContent = fig.summary;
    if (!svgEl) return;

    const tall = fam === 'v20' || fam === 'v24' || fam === 'v26' || fam === 'v27';
    svgEl.setAttribute('viewBox', tall ? '0 0 980 430' : (fam === 'v12' ? '0 0 980 425' : '0 0 980 420'));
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
