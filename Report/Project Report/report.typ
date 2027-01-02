// ---------- Impostazioni generali ----------
#set document(title: "P9: Does a language model use a concept, or merely encode it?")
#set page(paper: "a4", margin: 1in)   // equivalente di fullpage
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 1.2em, spacing: 1.2em)  // ~ doublespacing
#set heading(numbering: "1.1")

#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11pt)
#show heading: set block(above: 1.4em, below: 1em)

// ---------- Titolo ----------
#align(center)[
  #text(size: 17pt, weight: "bold")[P9: Does a language model use a concept, or merely encode it?] \
  #v(0.3em)
  #text(size: 12pt)[Explainable AI 2026/27] \
  #text(size: 12pt)[University of Padua]
  #v(1em)
  Marco Diotto - Riccardo Stefani \
  2185069 - 2185068
]

#v(1em)

// ---------- Abstract ----------
#align(center)[*Abstract*]
#pad(x: 2em)[
  Briefly summarise the problem, the research gap, the proposed solution,
  and the main results.
]

// ---------- Introduction ----------
= Introduction
Introduce the topic, explain its relevance to Explainable AI, and state
the objectives of the project.

// ---------- Related Work ----------
= Related Work -- Literature Review
Summarise the most relevant studies and compare their approaches,
strengths, and limitations. Cite the sources used.
// Use @key for citazioni nel testo; #cite(<key>, form: "prose") per Author (Year)
// e #cite(<key>) per (Author, Year).

// ---------- Research Gaps ----------
= Research Gap Discussion

== Overview of Research Gaps
Discuss the main limitations and open problems identified in the literature.

== Identification of the Research Gap(s) to Address
Identify the gap(s) addressed by the project and state the research question.

// ---------- Methodology ----------
= Methodology and Implementation

== Dataset
Regarding the dataset, we selected DynaSent, a three-class (positive, negative, neutral) English sentiment benchmark of roughly 121,000 sentences. We chose it for its difficulty: Round 1 collects real-world sentences often misclassified by models, while Round 2 contains adversarial sentences written by humans to fool a stronger model.

== Model
Regarding the model, we chose to compare RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`, 12 layers) and DistilBERT (`lxyuan/distilbert-base-multilingual-cased-sentiments-student`, 6 layers) to contrast a high-accuracy model with a lighter one. We then repeated the same pipeline after fine-tuning both on DynaSent to see whether higher accuracy changes concept encoding and usage.

== Overview of the Proposed Solution
We combined established XAI methods with new protocols to address our research gaps, resulting in the following pipeline:

1. *Establish baseline performance, classification score, and pooling.* Here, we report accuracy, macro-F1, and confusion matrices (overall and per round). We use pre-softmax logits to avoid saturation and mean pooling over non-padding tokens rather than only `<s>`.

2. *Choose concepts and select analysed layers.* Here, we select "has negation", "has contrast", and "has strong polarity", detected via regexes. Using validation probing (ROC-AUC) and CAV separability and selectivity, we select early, middle, and final layers (`L03`, `L07`, and `L12` for RoBERTa; `L02`, `L04`, `L05`, and `L06` for DistilBERT).

3. *Learn concept directions separately from evaluation.* Here, we adapt TCAV to text by taking the pre-softmax logit gradient with respect to token-level activations, averaging over non-padding tokens, and taking the dot product with the unit CAV (matching a uniform shift up to $1/|M|$). We evaluate on held-out data against 30 shuffled-label CAVs (two-sided t-test, Benjamini--Hochberg FDR).

4. *Measure detection and sensitivity with controls.* Here, building on the shuffled-label checks from Steps 2--3, we compare concept CAVs against a filler-word control CAV on concept-free sentences and length-matched CAVs to rule out lexical and length shortcuts.

5. *Compare with manually checked input edits.* Here, we build 18 minimal pairs (9 removals, 9 additions; 3 per concept) with stated expected effects and measure changes in pre-softmax logits and predicted classes.

6. *Choose intervention strengths on validation.* Here, we sweep $alpha$ against 100 matched random unit directions and select the smallest $|alpha|$ on the Pareto frontier (maximising net flip lift, minimising KL divergence) that retains at least 90% of the maximum lift.

7. *Apply additive steering and inspect disagreements.* Here, we evaluate steering on held-out test data against matched random controls, compare CAV ROC-AUC with causal flip lift, and inspect resistant cases and high-KL flips.

8. *Train SAEs, inspect alignment, and test causal effects.* Here, we train one centred ReLU SAE per target layer on non-padding tokens and check sparsity and fidelity (MSE, NMSE, cosine similarity, mean $L_0$, dead latents, agreement, KL). We select the top latent per concept by ROC-AUC (with shuffled controls), measure decoder-CAV cosine similarity (plus an L1 probe), and run residual-preserving ablation (versus 5 random latents) and clamping to test causal effects.

9. *Steer with probes and SAEs across magnitudes.* Here, we sweep a symmetric $alpha$ grid comparing CAV addition, SAE decoder-column addition, and active-latent steering against 100 random directions and a frequency-matched non-target latent, tracking KL divergence, dose-response, and Spearman monotonicity.

10. *Inspect concept presence versus usage.* Here, concept presence is given by the sentence-level regex labels (with CAV ROC-AUC checking layer encoding), while concept usage is tested by linear erasure on CAVs and unit `W_dec` columns (versus 30 random directions) and SAE latent zeroing (versus 15 frequency-matched latents). We measure the resulting flip rate, accuracy, and KL divergence (overall and split by presence) alongside Step 9 steering lift.

Eventually, we apply the exact same pipeline to fine-tuned RoBERTa and DistilBERT to check whether higher accuracy changes concept detection, steering sensitivity, and causal usage.

// ---------- Results ----------
= Results and Analysis

== Presentation of the Results with the Implemented Solution

We evaluate DistilBERT and RoBERTa, in both base and fine-tuned variants, on DynaSent under a shared probing, steering, and ablation protocol.

#figure(
  [
    #set text(size: 6.8pt)
    #table(
      columns: (1.15fr, 1.45fr, 0.95fr, 1.00fr, 1.02fr, 1.22fr, 1.05fr),
      align: (left, left, center, center, center, center, center),
      inset: (x: 3.5pt, y: 3.2pt),
      stroke: none,
      table.hline(y: 0, stroke: 0.9pt),
      table.header(
        [*Model*],
        [*Target layers (l/L)*],
        [*Acc / F1 #linebreak() (overall)*],
        [*Acc R1 / R2 #linebreak() (Δ R1−R2)*],
        [*CAV ROC-AUC #linebreak() mean [min–max]*],
        [*Length-match #linebreak() cav\_cos / |ΔAUC|*],
        [*Neutral filler #linebreak() ctrl (p \< 0.05)*],
      ),
      table.hline(y: 1, stroke: 0.55pt),
      [RoBERTa Base #linebreak() (12L, RB)],
      [L03 (0.25), L07 (0.58) #linebreak() L12 (1.00)],
      [0.652 / 0.649],
      [0.661 / 0.604 #linebreak() (Δ +0.057)],
      [0.955 #linebreak() [0.901–0.995]],
      [0.584 [0.41–0.77] #linebreak() max|ΔAUC| 0.020],
      [lex 24/27 #linebreak() (AUC 0.90–0.97)],
      [RoBERTa-FT #linebreak() (12L, RFT)],
      [L03 (0.25), L07 (0.58) #linebreak() L12 (1.00)],
      [0.777 / 0.774],
      [0.797 / 0.672 #linebreak() (Δ +0.125)],
      [0.928 #linebreak() [0.811–0.994]],
      [0.507 [0.29–0.75] #linebreak() max|ΔAUC| 0.043],
      [lex 26/27 #linebreak() (AUC 0.77–0.98)],
      [DistilBERT Base #linebreak() (6L, DB)],
      [L02 (0.33), L04 (0.67) #linebreak() L05 (0.83), L06 (1.00)],
      [0.439 / 0.392],
      [0.434 / 0.460 #linebreak() (Δ -0.025)],
      [0.952 #linebreak() [0.900–0.993]],
      [0.563 [0.47–0.69] #linebreak() max|ΔAUC| 0.025],
      [lex 34/36 #linebreak() (AUC 0.90–0.98)],
      [DistilBERT-FT #linebreak() (6L, DFT)],
      [L02 (0.33), L04 (0.67) #linebreak() L05 (0.83), L06 (1.00)],
      [0.687 / 0.680],
      [0.699 / 0.625 #linebreak() (Δ +0.074)],
      [0.955 #linebreak() [0.891–0.992]],
      [0.570 [0.47–0.74] #linebreak() max|ΔAUC| 0.023],
      [lex 33/36 #linebreak() (AUC 0.89–0.98)],
      table.hline(stroke: 0.9pt),
    )
  ],
  caption: [Task baselines and linear encoding robustness.],
) <tab:setup-encoding>

#figure(image("figures/fig1_hero_heatmap.pdf")) <fig-1>

@fig-1 provides a unified overview of CAV ROC-AUC, steering flip lift, and SAE latent zeroing across early, mid, and final depths. Linear decodability remains uniformly high across models and depths, whereas causal effects are comparatively sparse and fade out in the final layers.

#figure(image("figures/fig2_dose_response.pdf", width: 60%)) <fig-2>

Table 2 and Figure 2 cover additive steering, comparing held-out Pareto interventions and dose-response curves for negation across all models against random and matched latent controls, alongside off-target shifts.

Table 2 also reports concept erasure across models, comparing directional CAV ablation, SAE latent zeroing, and decoder-column projection relative to null baselines and target versus non-target flips.

== Analysis of the Results

Across all models, the results reveal a clear dissociation between linear encoding and causal use. High linear decodability ensures neither steering leverage nor ablation necessity: contrast remains readily decodable yet causally inert, whereas negation is the only concept showing consistent early-layer necessity across models. Strong polarity in DistilBERT Base exhibits a similar gap, and high performance on neutral lexical controls indicates that linear separability partly reflects background lexical correlations rather than the target construct.

Higher task accuracy does not translate into easier linear control. Fine-tuning reduces effective linear steering and rotates deep-layer concept directions in RoBERTa, while in DistilBERT it realigns minimal-pair polarity and shifts leverage toward strong polarity. Moving from DistilBERT to RoBERTa strengthens sensitivity to negation and sharpens early-layer SAE ablation selectivity, without making contrast causally active.

Across depth (Figure 1), representations transition from more modular, manipulable states in early layers to rotated, compressed spaces in final layers where global additive steering becomes largely inert.

Comparing dense directions and sparse features highlights the role of intervention scope. Adding a decoder column across all tokens outperforms mean CAV directions and sparse latent additions, since the latter act only where a latent fires and gain leverage mostly when activation frequency is high. Matched and null controls prove essential in the final layers, where random directions can match or exceed target interventions, distinguishing genuine mechanisms from out-of-distribution perturbations.

== Quality and Limitations
Discuss explanation quality, strengths, and limitations of the proposed solution.

// ---------- Conclusion ----------
= Conclusion
Briefly summarise the contribution and main findings, and suggest
possible future work.

= Way of working
- AI usage 
- Work distribution

// ---------- References ----------
// Aggiungi le voci BibTeX in references.bib.
// Per includere un esempio senza citarlo nel testo (come \nocite{example}):
// #cite(<example>, form: "omit")
#bibliography("references.bib", style: "apa", title: "References")
