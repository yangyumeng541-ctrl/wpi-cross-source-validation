# Cross-source validation of patent-based emerging technology identification: Evidence from electronic ceramics

## Abstract

Patent analysts increasingly add scientific publications to patent data when identifying emerging technologies, but it is rarely checked whether the resulting changes reflect real differences between science and technology or artefacts of cross-source topic assignment, source combination and patent counting. This study examines electronic ceramics. BERTopic is fitted to 21,499 invention patents filed in 2005–2023, yielding 22 technology topics, and 19,683 OpenAlex publications are assigned to these fixed topics by text similarity. Emergence is scored with four entropy-weighted indicators and Jenks natural breaks. Adding publication data moves firm-dominated multilayer ceramic capacitor composition topics down the ranking and science-intensive material systems up. Five core topics remain near the top of the ranking across topic partitions, citation treatments, corrected assignments, a TF-IDF mapping and family-level counting, whereas Jenks classifications change. Much of the top firm-held topic's patent-only lead reflects multi-office filing and disappears under family counting. Manual validation shows that 66% of 220 sampled assignments fall in the correct topic; a TF-IDF baseline is about as accurate on the same publications, and the two methods differ mainly in which publications they accept. Validation also shows that an apparent three-year publication lead in dielectric energy storage comes from general ferroelectric papers assigned to that topic. After validation, publications precede patents by two to five years in potassium sodium niobate, strontium titanate and microwave dielectrics. Adding a second source changes technology intelligence, but validated assignments, a stated combination rule and family-level counts are needed to separate genuine signals from artefacts.

KEYWORDS: Patent analysis; Technology intelligence; Emerging technology; Cross-source validation; Non-patent literature; BERTopic; Electronic ceramics

## 1. Introduction

Patent landscaping and technology scouting ask which technologies are gaining momentum, who drives them and where research and development (R&D) effort should go next. Patent data are the standard basis for these judgements, and a growing body of work detects emerging technologies from patent counts, classifications and text [@depaulo; @tseng; @bae]. Text-mining methods, from topic models to embedding-based clustering and fine-grained AI classification, now let analysts derive technology topics directly from patent documents [@aristodemou; @polzlbauer; @yangchen; @giuntelli]. Most quantitative studies operationalise emergence through novelty, growth, coherence and impact [@rotolo].

Patents record technology that applicants chose to protect, but they do not cover the whole research front, and they reach the public only after a publication delay. Scientific publications can therefore add an earlier or broader signal, and designs that combine publications with patent data have become more common [@hsieh; @wangwu]. Yet publication activity does not show that a technology has entered industrial use, and a second source brings its own noise. Whether adding publications improves a patent-based judgement or merely changes it is an empirical question.

Three steps in a combined analysis can change the result independently of any real difference between science and technology. First, publications must be aligned with patent topics, and a misaligned publication adds a spurious signal to the topic that absorbs it. Second, the two sources must be combined, and pooling counts lets the larger source dominate, while normalising each source separately treats a topic without publications as lacking evidence. Third, patents can be counted as records or as families, and multi-office filing inflates record counts for firms that file in several jurisdictions [@martinez]. Studies that add publications to patent analysis rarely validate the cross-source alignment or test how sensitive their conclusions are to these choices.

Electronic ceramics makes these issues visible because its science and technology are carried by different actors. Its industrial core, multilayer ceramic capacitors (MLCCs) and related passive components [@pan], is concentrated in a few Japanese and Korean firms that publish little. Its research frontier, including dielectric energy storage [@wangchemrev], lead-free piezoelectrics [@saito; @rodel] and low-loss microwave dielectrics [@sebastian], is driven largely by universities, many of them in China. A topic can therefore look emerging in publications while remaining quiet in patents, or the reverse.

This study fixes a patent-based topic taxonomy for 21,499 invention patents, maps 19,683 publications onto it, validates a stratified sample of the assignments manually and benchmarks the mapping against a simple baseline. It addresses three research questions:

- RQ1. Which technology topics appear emerging in a patent-only analysis of electronic ceramics in 2005–2023?
- RQ2. When publications are mapped onto the patent topics, do they lead or lag patents, and which apparent leads survive validation of the cross-source assignment?
- RQ3. How does the set of emerging topics change when publication data are added, and how much of the change depends on the combination rule, the mapping method and the patent counting unit?

The study contributes to patent information practice in three ways. First, it shows how cross-source validation changes a technology intelligence judgement: an apparent science lead in dielectric energy storage disappears once only publications on the topic's core subject are used. Second, it separates three analytical choices that alter the emerging set, namely the combination rule, the mapping method and the counting unit, and shows which conclusions survive all of them; earlier multi-source work re-clustered a pooled corpus and treated additional sources as further evidence for the same topics [@wangwu], whereas this study keeps the patent taxonomy fixed and treats disagreement between the sources as the object of analysis. Third, it turns the results into checks for analysts who add non-patent literature to patent landscapes. The theoretical distinction between science-push and industry-led technologies [@mowery; @dosi] is used to interpret the timing results, not as the main object of the study.

## 2. Literature review

### 2.1. Patent-based technology intelligence and emerging topic identification

Rotolo et al. [@rotolo] define an emerging technology by five attributes: radical novelty, relatively fast growth, coherence, prominent impact, and uncertainty and ambiguity. Quantitative studies typically measure only the first four, because uncertainty resists direct measurement. Small et al. [@small] combined direct citation and co-citation clustering to detect emerging topics in science and technology, and emergence scores built from such indicators are known to be sensitive to their design [@porter; @ranaei]. In the patent information literature, emerging technologies have been identified from patent counts, classifications and keywords in fields such as photovoltaics [@depaulo] and blockchain [@tseng], patent-based emergence indicators have been tested against successive technology generations [@bae], and technology opportunities identified from patents have been checked retrospectively [@sun]. Topic models shifted the unit of analysis from citation clusters and keywords to text: from latent Dirichlet allocation (LDA) [@blei], applied to patent mining together with patent metadata [@polzlbauer], to embedding-based BERTopic [@grootendorst], which reduces sentence embeddings [@reimers] by uniform manifold approximation and projection (UMAP) [@mcinnes] and clusters them with hierarchical density-based spatial clustering of applications with noise (HDBSCAN) [@campello]. BERTopic has been used to map the life cycles of sustainable technologies from patents [@yangchen], and AI-based fine-grained classification of patents has been proposed to support strategic analysis [@giuntelli], within a wider shift towards machine learning in patent analytics [@aristodemou; @krestel]. These studies refine how topics are derived from patents; this study instead asks how a second source changes the judgement drawn from a given patent taxonomy.

### 2.2. Integrating patent and scientific publication data

The relation between science and technology has long been studied through patent references to the scientific literature. Narin et al. [@narin] documented a rising reliance of US patents on public science, indicators for the scientific citations in patents continue to be developed [@velayos], and patent data have been used to assess science–industry linkage in China [@motohashi]. Meyer [@meyer] cautioned that such citations do not show that science pushed a given invention. The debate on technology push and demand pull [@mowery; @dosi] suggests that the order of scientific and technological activity differs across technological regimes, which implies that publications should precede patents in science-push topics, while patents should precede, or exist without, publications in industry-led topics. For technology intelligence, publications and patents have been compared to detect technological fronts [@shibata], combined to forecast patenting areas in wind power [@hsieh], and fused with GitHub repositories in a pooled BERTopic corpus scored on growth, novelty, continuity and impact with entropy weights [@shannon; @zou] and Jenks natural breaks [@jenks] [@wangwu]. The present study adopts that indicator system so that its results can be compared directly.

### 2.3. Cross-source topic alignment, validation and analytical bias

Combining sources raises three problems that matter for the reliability of patent-based intelligence. The first is alignment. Pooling texts of different genres before clustering can produce source-specific clusters rather than content-based ones, whereas assigning one source to a taxonomy derived from the other keeps the taxonomy interpretable but leaves the quality of each assignment open. Validating assignments against manual coding, and reporting how many documents are matched at all, is therefore part of the method rather than an optional check; retrospective validation is likewise used to test patent-based opportunity identification [@sun]. The second is the combination rule: pooling counts before computing growth or continuity lets the larger source dominate each topic's trajectory, which is reasonable when the sources describe the same activities but less safe when one source is nearly absent for some topics. The third is the counting unit and coverage of the underlying databases. Patent counts depend on how families are defined [@martinez], and bibliographic databases differ in coverage [@visser]. Few emerging-topic studies that combine patents and publications report how their conclusions change across these three choices.

## 3. Materials and methods

Fig. 1 summarises the design: patents define a fixed topic taxonomy, publications are mapped onto it, the counting unit, the assignments and the mapping are checked, and the three research questions are then addressed in turn.

![Fig. 1. Research framework: patents define a fixed topic taxonomy, publications are mapped onto it, three cross-source validation checks (patent counting unit, manual assignment coding, mapping benchmark) precede the three analyses (RQ1–RQ3), and the results are read under eight robustness specifications and three topic partitions. RQ, research question; UMAP, uniform manifold approximation and projection; HDBSCAN, hierarchical density-based spatial clustering of applications with noise; c-TF-IDF, class-based term frequency–inverse document frequency; TF-IDF, term frequency–inverse document frequency; P5, P10, P25, P50, 5th, 10th, 25th and 50th percentiles.](Figure1_framework.png)

### 3.1. Data

TABLE: Table 1. Data sources.
| Source | Platform | Scope | Records | Text used | Impact variable |
| Patents | IncoPat | Invention applications and grants, application years 2005–2023, after technical-relevance screening | 21,499 | English title (twice) + English abstract | Forward citations |
| Publications | OpenAlex | Articles and reviews in English, publication years 2005–2023, title search mirroring the patent query | 19,683 (9,607 with abstract) | Title (twice) + abstract where available | Citation count |

The patent corpus is the screened invention-class subset of a bilingual IncoPat search on electronic ceramics. The main analysis counts patent records, because each record carries its own text, applicant and citation data and the topic model is fitted to records. As a sensitivity analysis, records are also consolidated into IncoPat simple patent families under two rules. Under the main family rule, the earliest application of each family in the full corpus is kept and the family takes that record's topic; families whose earliest record is a topic outlier are dropped, so the 17,602 topic-assigned records, which span 11,212 families, yield 11,147 topic-assigned families. Under the alternative rule, families are deduplicated within each topic, so that a family counts once in every topic in which it has a record (11,315 topic–family pairs). Publications come from OpenAlex [@priem]. The publication query uses the English title terms of the patent search (e.g. dielectric, piezoelectric, ferroelectric and semiconductor ceramics; ceramic capacitors and resistors). In a 200-record random sample, 88.0% of publications were judged strictly relevant (95% CI 82.8–91.8%) and 96.5% relevant under a lenient criterion. Blank patent citation fields are treated as zero; the share of records with citation data falls from about 70% in 2005–2016 to 12% in 2023. The observation window ends in 2023 because patent applications are normally published 18 months after filing and forward citations take several years to accumulate, so records for 2024–2025 were incomplete at the time of retrieval.

### 3.2. Patent topics (RQ1)

Patent texts are embedded with all-MiniLM-L6-v2 and clustered with BERTopic (UMAP: 15 neighbours, 5 components, cosine, seed 42; HDBSCAN: minimum cluster size 120, minimum samples 20; class-based TF-IDF (c-TF-IDF) over 1–2-grams). The model yields 23 topics, with 18.1% of patents classified as outliers. Each topic was labelled from its c-TF-IDF terms, primary International Patent Classification (IPC) groups, main applicants and a sample of titles (Appendix Table A.1). One topic (493 patents) was merged into the microwave-dielectric topic after manual review: 95.3% of its records came from a single university and shared one drafting template, and its centroid similarity to the microwave-dielectric topic was 0.899, against a median of 0.70 across all topic pairs. The main specification therefore has 22 topics; the unmerged 23-topic solution is reported as a sensitivity analysis.

### 3.3. Cross-source mapping, validation and benchmark

Publications and patents are not re-clustered as a pooled corpus. Patent texts are long and uniform in style, whereas half of the publications have titles only, so pooled clustering would risk separating documents by source rather than by technology. Instead, each publication is embedded with the same model and the same document format, then assigned to the patent topic whose centroid is most similar (cosine). A publication is accepted only if its similarity reaches the 5th percentile of the patents' own similarities to that centroid; otherwise it is left unmatched. The threshold is therefore determined by each topic's internal spread rather than chosen arbitrarily.

To check the assignment, a random sample of 220 matched publications, stratified by topic, was examined manually; each publication was coded as correct, adjacent (the right material family, but another patent topic fits better, which the coder named) or wrong (with the better topic named where one exists). The sample was allocated to topics in proportion to their matched publications, with at least three per topic (random seed 20261109); a publication was coded correct when its main subject, judged from title and abstract, matched the topic label. Each publication was first pre-coded with the generative AI tool described in Section 3.8 and then checked by the author, who changed 5 of the 220 codes. The coding record, with both the pre-codes and the final codes, is provided as Supplementary Table S1. To test whether misassignment drives the results, two corrections are applied: T6 is re-scored from its core-subject publications only, and publications whose best and second-best topic similarities differ by less than the 25th or 50th percentile of this margin are set unmatched.

The coded sample also serves as a benchmark for alternative mappings. Each coded publication receives a reference topic: the assigned topic if coded correct, the named better topic if coded adjacent or wrong, and "unmatched" if no patent topic fits; two publications coded adjacent that named their assigned topic as the better one are excluded, leaving 218. The main mapping is compared with stricter thresholds (10th percentile), the margin filters above, and a TF-IDF baseline (unigrams and bigrams, English stop words removed, sublinear term frequency) that uses the same nearest-centroid rule and the same topic-specific 5th-percentile threshold computed in TF-IDF space, and that is also run without a threshold. For each mapping, precision is the share of retained sample publications assigned to their reference topic, reported with the share of all 19,683 publications it matches. Because the sample was drawn from the main mapping, each alternative is also compared with the main mapping on the same retained publications.

### 3.4. Emergence indicators

For topic *k* with $N_{k,t}$ documents in year *t* over a period of *T* years, growth, novelty, continuity and impact are defined as in Wang and Wu [@wangwu]:

$$G_k = \frac{1}{T-1}\sum_{t=2}^{T}\frac{N_{k,t}-N_{k,t-1}}{N_{k,t-1}+1}$$ (1)

$$N_k = \frac{1}{n_k}\sum_{i=1}^{n_k} t_i$$ (2)

$$C_k = \frac{\sum_{t=2}^{T}\min(N_{k,t},N_{k,t-1})}{\sum_{t=1}^{T}N_{k,t}}$$ (3)

$$I_k = \frac{1}{n_k}\sum_{i=1}^{n_k}\log(1+c_i)$$ (4)

where $n_k$ is the number of documents in topic *k*, $t_i$ the filing or publication year of document *i* and $c_i$ its citation count. Citation counts are scaled within each source before averaging. The four indicators are min–max normalised across topics, weighted by the entropy method [@zou], and summed into a composite score. Topics in the top class of a three-class Jenks natural-breaks partition [@jenks] of the scores are labelled emerging. Because a Jenks cut fitted to about 20 scores is sensitive to small changes, ranks are reported alongside the emerging sets. Three alternative treatments of patent citations are also tested: dropping the impact indicator, treating blank citation fields as missing rather than zero, and replacing log citations with percentile ranks within each source and year.

### 3.5. Lead–lag classification (RQ2)

For each topic, the study computes the difference between the median publication year and the median patent year, with a 95% bootstrap interval (1,000 resamples), and the difference in the years at which cumulative counts reach 50%. Both are expressed relative to the corpus-wide difference (publications are one year earlier overall). A cross-correlation of first-differenced annual shares supplements these measures. A topic is patent-dominated if it has fewer than 30 matched publications or fewer than 0.05 publications per patent; science-push if the median-difference interval lies below zero and the cumulative-50% difference is at most −1 year; industry-led in the mirror case; and co-evolving otherwise. These labels describe temporal order only; they do not show that the publications caused the patented inventions.

### 3.6. Ablation design (RQ3)

The ablation compares a patent-only arm with a dual-source arm. In the main dual-source arm each indicator is min–max normalised across topics within each source and the two sources are averaged; a topic with fewer than 30 publications receives a scientific signal (publication-based indicators) of zero. This rule embodies a definition: a topic without scientific activity cannot be a dual-evidence emerging topic. Floors of 10 and 50 publications are also tested. Two comparison arms are reported: averaging over available sources only (no zero for missing science), and pooling patent and publication counts before computing indicators, as in Wang and Wu [@wangwu]. A publication-only arm is shown for reference. Agreement is measured with the Jaccard index of emerging sets and Spearman and Kendall rank correlations of composite scores. The patent-only and dual-source arms are also recomputed with the TF-IDF mapping and with family-level patent counts.

### 3.7. Robustness

Each analysis is repeated under eight specifications: the main setting; similarity thresholds at the 1st and 10th percentiles and no threshold; title-only embeddings on both sides; publications with abstracts only; publications flagged as film-related removed; and publication years shifted back one year as a proxy for publication lag. All eight are run on three topic partitions: the unmerged 23 topics, the main 22 topics, and a coarser partition that also merges five dielectric-composition topics.

### 3.8. Software and use of generative AI

All analyses were run in Python 3.12.14 with BERTopic 0.17.4, sentence-transformers 6.2.0, umap-learn 0.5.12, hdbscan 0.8.44, scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1 and PyTorch 2.15.0 (CPU build). The analysis code is provided as Supplementary Code S1.

A generative AI tool, Claude Opus 5.5 (Anthropic; used through Claude Code in November 2026), was used to write and run the analysis code, pre-code the validation sample (Section 3.3), summarise intermediate results, draft the English manuscript and prepare the figures. The author designed the study, set the research questions, made the analytical decisions (including the topic merge and the source-combination rule), checked the code and outputs, and revised the text.

## 4. Results

### 4.1. Patent topics and patent-only emergence (RQ1)

The 22 patent topics span the field's value chain, from powders and pastes to dielectric compositions, components and modules. Two component topics are by far the largest: MLCC structure (T0, 5,086 patents) and multilayer-component terminations (T1, 4,012). When patents alone are used, the entropy weights favour growth (0.406) over continuity (0.235), impact (0.188) and novelty (0.172). The Jenks cut (score ≥ 0.576) labels two topics as emerging (Table 2).

TABLE: Table 2. Top eight topics by patent-only composite score (main specification, 22 topics, record counts). Full topic labels are given in Appendix Table A.1.
| Rank | Topic | Patents | Growth | Mean year | Continuity | Score | Emerging |
| 1 | T19 MLCC compositions | 132 | 0.691 | 2015.9 | 0.667 | 0.678 | Yes |
| 2 | T8 BaTiO3 dielectrics | 436 | 0.290 | 2015.5 | 0.778 | 0.576 | Yes |
| 3 | T12 KNN | 216 | 0.279 | 2015.5 | 0.699 | 0.553 | No |
| 4 | T15 Porcelain microstructure | 175 | 0.467 | 2009.3 | 0.714 | 0.533 | No |
| 5 | T6 Energy storage | 549 | 0.198 | 2017.9 | 0.741 | 0.525 | No |
| 6 | T3 Microwave dielectrics | 1,719 | 0.126 | 2016.0 | 0.827 | 0.513 | No |
| 7 | T0 MLCC structure | 5,086 | 0.111 | 2015.9 | 0.830 | 0.495 | No |
| 8 | T11 Lead-free piezo | 254 | 0.197 | 2016.1 | 0.768 | 0.492 | No |

The top-ranked topic, T19, is concentrated in one firm: Samsung Electro-Mechanics holds 44% of its patents. Its lead is also an artefact of the counting unit. Its 132 records span 57 simple families, so much of its growth comes from the same inventions filed in several offices; 47 of these families have their earliest record in T19, while the earliest records of the other ten are outliers or fall in T0, T9 or T10. When families take the topic of their earliest record, T19 falls to rank 11 in the patent-only arm and the patent-only emerging set becomes T3, T6, T8, T11, T12, T15 and T21; when families are deduplicated within each topic instead, T19 falls to rank 18. The decline therefore comes from consolidating multi-office filings rather than from the rule that assigns families to topics. The record-level emerging set is, moreover, fragile across topic partitions: under the unmerged 23-topic partition it contains six topics (T3, T7, T8, T12, T15, T19); under the coarser partition it contains T6, T8 and T12. Because the Jenks cut is fitted to only about 20 scores, small changes in how topics are split or counted are enough to move topics across it.

### 4.2. Cross-source mapping: validation and benchmark

Of the 19,683 publications, 23.9% pass the projection threshold (60.3% at the 1st-percentile threshold). In the validation sample, 66.4% of matched publications (95% CI 60–72%) were assigned to the correct topic, a further 27.7% to an adjacent topic and 5.9% to a wrong one; weighted by topic size, the shares of correct and of correct or adjacent assignments are 69.3% and 96.6%. Precision is high for KNN (10 of 10), microwave dielectrics (19 of 20) and lead-free piezoelectrics (16 of 17), but low for dielectric energy storage (26 of 67), which also attracts general ferroelectric and piezoelectric studies. Per-topic samples are small, so these figures are indicative only (for KNN, the 95% interval is 72–100%).

Table 3 compares the main mapping with stricter rules and a TF-IDF baseline on the 218 publications with a usable reference topic (the two excluded publications account for the difference between 67.0% and the 66.4% reported above). Stricter rules raise precision only slightly: a 10th-percentile threshold or a median margin filter gives 69–72% while discarding half or more of the sample and of all publications. The TF-IDF baseline with the same threshold rule retains 137 of the 218 publications and assigns 79.6% of them correctly, but the main mapping is almost as precise on the same 137 publications (77.4%); without a threshold the two methods are close (64.7% and 67.0%). The simple baseline is therefore about as accurate as the sentence-embedding mapping on this sample, and the methods differ mainly in which publications they accept: they agree on 75% of the sample when neither applies a threshold, and the TF-IDF threshold matches 39.9% of all publications against 23.9% for the main mapping. Because the sample was drawn from the main mapping and its reference topics were coded from that assignment, the benchmark cannot show that either method is superior; it does show that the choice of mapping is not innocuous.

TABLE: Table 3. Cross-source mapping benchmark on the 218 coded publications with a reference topic. Precision is the share of retained sample publications assigned to their reference topic; the last column gives the precision of the main mapping on the same retained publications.
| Mapping | Share of all publications matched | Sample publications retained | Precision (95% CI) | Main mapping, same publications |
| Embedding, P5 threshold (main) | 23.9% | 218 | 67.0% (60–73) | 67.0% |
| Embedding, P10 threshold | 11.7% | 93 | 68.8% (59–77) | 68.8% |
| Embedding, P5 + margin filter P25 | 17.9% | 165 | 69.7% (62–76) | 69.7% |
| Embedding, P5 + margin filter P50 | 12.0% | 110 | 71.8% (63–79) | 71.8% |
| TF-IDF, P5 threshold | 39.9% | 137 | 79.6% (72–85) | 77.4% |
| TF-IDF, no threshold | 100% | 218 | 64.7% (58–71) | 67.0% |

### 4.3. Science–technology timing after validation (RQ2)

On the basis of timing, the topics fall into four groups (Fig. 2).

![Fig. 2. Median publication year minus median patent year by topic, net of the one-year corpus-wide offset, for the nine topics with at least 30 matched publications and a publication-to-patent ratio of at least 0.05. Whiskers show 95% bootstrap confidence intervals (1,000 resamples). The open diamond re-estimates T6 from the 420 publications whose title or abstract names energy storage, relaxor, electrocaloric or antiferroelectric behaviour.](Figure2_lead_lag.png)

*Science-push.* Before validation, seven topics meet the science-push criteria: publications appear earlier than patents by more than the corpus-wide offset. The clearest are KNN (T12; median difference −5 years, 95% CI −6 to −2) and lead-free piezoelectrics (T11; −3, CI −4 to −1); T12 keeps this label in 8 of 8 robustness specifications and T11 in 7. Strontium titanate and barium strontium titanate (BST) dielectrics (T21) and microwave dielectrics (T3) follow, at −3 and −2 years respectively; the T21 lead persists when only publications naming strontium titanate or BST are used (−4 years). Dielectric energy storage (T6; 1,573 publications vs 549 patents) also shows a lead (−3 years, CI −3 to −2), but it does not survive validation. The 420 publications that name the topic's core subject are contemporaneous with its patents (0 years, CI 0 to +1), whereas the remaining 1,153, mostly general ferroelectric and piezoelectric studies, are older (−4 years). T6 is therefore treated as co-evolving rather than science-push, which leaves six science-push topics. When ambiguous assignments are removed, KNN, strontium titanate and microwave dielectrics remain science-push, whereas lead-free piezoelectrics and BaTiO3-based dielectrics keep a two- to three-year median lead but no longer meet both criteria and become co-evolving, and T18 falls below the publication floor. The science-push topics are patented mainly by Chinese applicants and largely by universities and research institutes. Family-level counting, under either family rule, leaves these classifications unchanged (KNN −4 years).

*Industry-led.* Patents precede publications in lead zirconate titanate (PZT) piezoelectrics (T2; +2 years, CI +1 to +2) and glass-ceramic and low-temperature co-fired ceramic (LTCC) dielectrics (T13; +3, CI +1 to +5). Only 8% of T13 patents have Chinese applicants. With family counts, T2 becomes co-evolving (+1 year), while T13 remains industry-led.

*Patent-dominated.* Thirteen topics have little matched publication evidence. MLCC structure (T0) has 50 matched publications for 5,086 patents; multilayer-component terminations (T1) and four dielectric-composition topics (T10, T19, T20 and, nearly, T9) have none or fewer than five. Their applicants are almost entirely Japanese and Korean firms: Chinese applicants hold at most 9% of patents in T0, T1, T5, T9, T10, T19 and T20. The absence of matched publications is consistent with firm-led patenting, but it may also reflect the publication query, the granularity of these topics and the matching threshold.

### 4.4. Adding publication data (RQ3)

Adding publication data shifts the emerging set from firm-dominated composition topics to university-driven material systems. In the main dual-source arm, six topics are emerging: T6, T11, T3, T8, T18 and T12. T19 drops from rank 1 to rank 11 (Table 4). Agreement with the patent-only arm is low for the emerging set (Jaccard 0.14) and moderate for the full ranking (Spearman 0.67, Kendall 0.55).

TABLE: Table 4. Rank changes between the patent-only and main dual-source arms (record counts). T6 counts include general ferroelectric studies; Table 6 re-scores T6 from its core-subject publications. Full topic labels are given in Appendix Table A.1.
| Topic | Patent-only rank | Dual-source rank | Change | Matched publications |
| T6 Energy storage | 5 | 1 | +4 | 1,573 |
| T11 Lead-free piezo | 8 | 2 | +6 | 408 |
| T3 Microwave dielectrics | 6 | 3 | +3 | 482 |
| T8 BaTiO3 dielectrics | 2 | 4 | −2 | 245 |
| T18 Dielectric filters | 14 | 5 | +9 | 31 |
| T12 KNN | 3 | 6 | −3 | 237 |
| T19 MLCC compositions | 1 | 11 | −10 | 0 |

Five topics form a stable core. In the eight robustness specifications, T6, T8, T11 and T12 are emerging in all eight and T3 in seven. All five are emerging in the dual-source arm under each of the three topic partitions, so the core does not depend on how topics are split. T18 is less stable (3 of 8 specifications), as it has only 31 matched publications. The ranks of the core topics also hold under alternative treatments of patent citations and other publication floors (Table 5): in the dual-source arm, all five stay within the top seven ranks in every setting except when the impact indicator is dropped, where T12 falls to rank 10, and T19 stays between ranks 10 and 12, against rank 1 in every record-level patent-only setting. The Jenks sets are less stable: when blank citations are treated as missing or impact is age-normalised, the dual-source cut isolates T6 alone, because its score lies well above the rest.

TABLE: Table 5. Dual-source ranks of the core topics and T19 under alternative citation treatments and publication floors (main specification, 22 topics, record counts). The last column gives the rank of T19 in the patent-only arm.
| Setting | T3 | T6 | T8 | T11 | T12 | T19 | T19 (patent-only) |
| Main (blank citations = 0) | 3 | 1 | 4 | 2 | 6 | 11 | 1 |
| Impact indicator dropped | 5 | 1 | 3 | 4 | 10 | 11 | 1 |
| Blank citations treated as missing | 4 | 1 | 6 | 3 | 2 | 12 | 1 |
| Age-normalised impact | 4 | 1 | 6 | 3 | 5 | 11 | 1 |
| Publication floor 10 | 6 | 1 | 2 | 3 | 7 | 12 | 1 |
| Publication floor 50 | 4 | 1 | 3 | 2 | 5 | 10 | 1 |

Correcting the assignments, changing the mapping and counting families does not change this picture (Table 6). When T6 is scored from its 420 core-subject publications only, its publication growth rises from 0.082 to 0.245 and its mean publication year moves from 2014.9 to 2017.0, so T6 remains first in the dual-source arm and the other four core topics rank second to fifth. Removing ambiguous assignments keeps all five core topics within the top six ranks, while T19 moves to rank 9 or 10. With the TF-IDF mapping, T6 remains first, the other core topics rank second to sixth and T19 eleventh. With family counts, the dual-source arm ranks the five core topics first to fifth under both family rules, and labels exactly these five as emerging when families take the topic of their earliest record (T2 is added under within-topic deduplication), while T19 falls to rank 15 or 19. The Jenks sets vary with each choice, from T6 alone to six topics. The core is therefore stable in rank, but whether all five clear the Jenks cut depends on the specification.

TABLE: Table 6. Dual-source ranks of the core topics and T19 after correcting assignments, changing the mapping and counting families (main specification, 22 topics).
| Setting | Matched share | T3 | T6 | T8 | T11 | T12 | T19 | Jenks emerging set |
| Main | 23.9% | 3 | 1 | 4 | 2 | 6 | 11 | T3, T6, T8, T11, T12, T18 |
| T6 core-subject publications only | 18.1% | 4 | 1 | 3 | 2 | 5 | 11 | T6 |
| Ambiguous assignments removed (P25) | 17.9% | 6 | 1 | 2 | 3 | 4 | 10 | T0, T3, T6, T8, T11, T12 |
| Ambiguous assignments removed (P50) | 12.0% | 5 | 1 | 3 | 2 | 4 | 9 | T3, T6, T8, T11, T12, T13 |
| Both corrections (T6 core, P50) | 9.5% | 5 | 1 | 2 | 3 | 4 | 9 | T6, T8, T11 |
| TF-IDF mapping (P5) | 39.9% | 5 | 1 | 4 | 6 | 2 | 11 | T6, T12, T17 |
| Family counts, earliest record decides topic | 23.9% | 3 | 1 | 5 | 2 | 4 | 15 | T3, T6, T8, T11, T12 |
| Family counts, deduplicated within topic | 23.9% | 3 | 1 | 4 | 2 | 5 | 19 | T2, T3, T6, T8, T11, T12 |

The comparison arms show why the combination rule matters. When a missing scientific signal is not set to zero, the emerging set is T6, T15 and T19; T6 remains emerging in 7 of 8 specifications, but most firm-dominated topics stay near the top. When counts are pooled before the indicators are computed, the emerging set reduces to T6 and T19. This is because, in a pooled design, topics without publications retain their patent-only growth, whereas topics with steady publication volumes have their growth flattened; pooling therefore favours topics without science. The shift reported above thus depends partly on the definition built into the main rule, under which a topic without scientific activity cannot be a dual-evidence emerging topic, and partly on the counting unit: with family counts, the patent-only arm already places T19 eleventh or eighteenth, and under the earliest-record rule it shares five of its seven emerging topics with the dual-source arm.

### 4.5. Implications for patent intelligence and technology monitoring

Table 7 translates the topic-level results into monitoring guidance that the data support. It does not assess commercial potential or the competitive position of individual firms, which this study did not measure.

TABLE: Table 7. Topic-level findings and the monitoring guidance they support.
| Topic | Finding | Monitoring guidance supported by the data |
| T12 KNN piezoelectrics | Publications precede patents by 4–5 years under record and family counts and all corrections | Publications are a useful early-warning signal alongside patents |
| T3 Microwave dielectrics | Publications precede patents by 2 years; core topic in 7 of 8 specifications and every partition | Track research and patenting together |
| T6 Dielectric energy storage | Apparent 3-year publication lead disappears when only core-subject publications are used | Validate topic assignments before reading a publication lead; broad topics absorb general literature |
| T0 MLCC structure | 5,086 patent records, about 2,500 families, 50 matched publications | Patents are the main observation window; limited matched publications are not evidence of no research |
| T19 MLCC dielectric compositions | Rank 1 patent-only with record counts, rank 11 or 18 with family counts; no matched publications | Count families before ranking firm-held topics; a dual-source rule that zeroes missing science demotes such topics by definition |

## 5. Discussion

### 5.1. Differences between patent and publication signals

Patents and publications cover different parts of the field. With record counts, patents alone point to firm-specific dielectric compositions for MLCCs, the field's commercial core, whereas publications point to energy storage and lead-free piezoelectrics, the field's research frontier. The timing results are consistent with this gap: KNN, strontium titanate and microwave dielectric topics, and less robustly lead-free piezoelectrics, show publications two to five years ahead of patents, with patents filed mostly by Chinese universities, while the commercial core has little matched publication evidence. This pattern fits the view that technological regimes differ in how science enters invention [@dosi]: composition and process improvements for MLCCs are made inside a few firms and protected by patents rather than published, while new lead-free material systems were explored first in academic laboratories, partly under regulatory pressure to replace lead-based compositions [@rodel]. Comparable lags between publications and patents have been reported for nanotechnology [@finardi]. Temporal order alone, however, does not show that publications enabled the patents; linking patents to the scientific articles they cite [@ahmadpoor; @marx] would provide more direct evidence. For monitoring, the implication is that indicators built on publications would overstate China's position in the commercial core, and indicators built on patents would miss its research strength.

### 5.2. Validation and bias in cross-source topic assignment

Adding a second source is not automatically an improvement. Without validation, the energy-storage topic showed a three-year science lead that disappeared once only publications on its core subject were used: a broad patent topic had absorbed general ferroelectric literature. The overall assignment precision of about two-thirds, with nearly all remaining assignments in an adjacent topic, is adequate for topic-level rankings, which stayed stable under every correction, but not for reading the timing of an individual broad topic without a check. The benchmark adds that a simple TF-IDF mapping is about as accurate on the same publications; the choice of mapping mainly changes which publications are matched and therefore which topics clear the Jenks cut. Projecting publications onto a fixed patent taxonomy keeps the taxonomy interpretable, at the cost of leaving many publications unmatched (76% at the main threshold), and comparing papers and patents to detect technological fronts [@shibata] likewise requires checking what each topic absorbs.

The patent side carries its own biases. BERTopic clusters of patents can encode applicant drafting templates as well as technology: in the unmerged 23-topic solution, 95% of one topic consisted of a single university's template patents, which became "emerging" through a short filing burst. Record counts inflate topics whose applicants file the same invention in several offices; here, family counting removed the patent-only lead of the top Samsung-dominated topic under both family rules. Emergence scores are known to be sensitive to indicator design [@porter; @ranaei], and these results add the mapping method and the counting unit as further sources of sensitivity.

### 5.3. Implications for patent intelligence and technology forecasting

The rule for combining sources is a substantive choice, not a technical detail. Pooled counts let the larger source drive each topic's trajectory, so topics without publications keep their patent-only growth; normalising within each source before combining makes the scientific signal count equally for every topic, but implies that a topic with no scientific activity cannot be a dual-evidence emerging topic. For analysts who prepare patent landscapes or technology scouting reports, the results suggest five checks. First, state whether the question concerns commercial or academic emergence, and which combination rule follows from it. Second, keep the patent taxonomy fixed and assign publications to it, so that the topics remain recognisable patent technologies with identifiable applicants and IPC groups. Third, report the matched share and validate a sample of publication-to-topic assignments before reading publication timing, and compare the mapping with a simple baseline. Fourth, count patent families, or at least report family-level results, before ranking topics held by firms that file internationally. Fifth, check applicant concentration per topic and report ranks alongside any Jenks or threshold-based emerging label, because such labels move with small changes in topic splitting, counting and mapping.

## 6. Conclusions and limitations

Adding publications to a patent-based emerging-topic analysis changes the technology intelligence it produces, but not all of the change reflects real differences between science and technology. With record counts, adding publication data moves firm-dominated composition topics down the ranking and science-intensive material systems up; five core topics remain near the top of the ranking across topic partitions, citation treatments, corrected assignments, an alternative mapping and family-level counting, whereas their classification as emerging by Jenks breaks is less stable. Part of the shift comes from analytical choices: the combination rule defines whether topics without publications can emerge, and family counting alone removes much of the patent-only lead of the top firm-held topic. Validation of the cross-source assignment is decisive for timing: an apparent science lead in dielectric energy storage was an assignment artefact, whereas publications lead patents by two to five years in KNN, strontium titanate and microwave dielectrics under all corrections and both counting units. Which topics an analysis calls emerging therefore depends on which source it reads, how the sources are combined and counted, and whether the cross-source assignment is validated.

The study has several limitations.

- *Topic solution.* BERTopic results depend on the UMAP and HDBSCAN settings and on the random seed, so the number and boundaries of topics are not unique. Results are therefore reported for three partitions; the core findings hold in all of them, although the patent-only emerging sets vary between partitions.
- *Patent counting.* The main analysis counts patent records, so topic sizes overstate the number of distinct inventions, mainly for firm-held topics filed in several offices. Family-level results are reported as a sensitivity analysis under two rules for assigning families to topics; they confirm the core topics and the timing classes, but they change the patent-only emerging set. Simple families follow the IncoPat definition, and other family definitions may group records differently.
- *Projection coverage.* Only 23.9% of publications pass the main similarity threshold. Unmatched publications may cover research directions with no patent counterpart, which this design cannot detect; title words over-represented among them point to superconducting, ionic-conducting, giant-permittivity (e.g. CaCu3Ti4O12) and spectroscopic studies. Limited matched publications for a topic do not show that no related research exists.
- *Assignment validation and benchmark.* The check covers 220 publications pre-coded by a generative AI tool and checked by the author rather than by independent domain experts, and the core-subject re-estimate for T6 relies on keyword matching. The benchmark sample was drawn from the main mapping, so it compares methods on publications that this mapping accepted. Independent expert coding of a sample drawn from all publications would strengthen both.
- *Time anchors.* Publications are dated by publication year and patents by application year. Shifting publications back one year leaves the conclusions unchanged, but true lags may vary by topic.
- *Citations.* Patent forward-citation fields are increasingly blank in recent years (12% coverage in 2023), so impact is understated for recent topics, although the ranks of the core topics are robust to alternative treatments of blank fields.
- *Data sources.* Results rest on one patent database and one bibliographic database, whose coverage differs from that of other databases [@visser], with title-based retrieval; precision of the publication query was checked on a sample, recall was not.

Future work could draw a validation sample from all publications, compare further mapping methods, link publications and patents through inventor–author matching or patent citations to science, and test whether science-push topics later shift to firm-led patenting.

## Data availability

Publication metadata were retrieved from OpenAlex and are openly available. Patent records were exported from IncoPat under a commercial licence and cannot be redistributed. Patent publication numbers with topic assignments, publication-to-topic assignments, the validation sample, topic-level results, the mapping benchmark, the family-level results and the analysis code are provided as supplementary material (Tables S1–S4 and Code S1). Table S3 also gives anonymised family groups and representative flags, so that the family grouping and the family-level timing results can be checked directly; recomputing the indicators and the mapping requires the licensed patent records and the publication texts.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author used Claude Opus 5.5 (Anthropic; accessed through Claude Code, November 2026) to write and run analysis code, pre-code the validation sample, summarise results, draft the manuscript text and prepare the figures. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.

## Appendix A. Topic labels

TABLE: Table A.1. Patent topic labels, main specification. Applicant names are unified only for obvious spelling variants.
| Topic | Label | Patents | Main primary IPC group | Largest applicant |
| T0 | MLCC structure and internal electrodes | 5,086 | H01G4 (90%) | Samsung Electro-Mechanics |
| T1 | Multilayer ceramic components: terminations and plating | 4,012 | H01G4 (85%) | Samsung Electro-Mechanics |
| T2 | Lead-based (PZT) piezoelectric ceramics and actuators | 1,634 | C04B35 (56%) | TDK |
| T3 | Microwave dielectric ceramics (incl. merged T7) | 1,719 | C04B35 (96%) | Guilin University of Technology |
| T4 | Thermistors and varistors (PTC, NTC, ZnO) | 811 | H01C7 (50%) | Murata |
| T5 | Conductive pastes and dispersants | 666 | H01B1 (40%) | Sumitomo Metal Mining |
| T6 | Dielectric energy storage and relaxor ferroelectrics | 549 | C04B35 (89%) | Shanghai Institute of Ceramics, CAS |
| T8 | BaTiO3-based capacitor dielectrics | 436 | C04B35 (83%) | Tianjin University |
| T9 | Dielectric ceramic compositions (TDK) | 406 | C04B35 (78%) | TDK |
| T10 | Dielectric compositions for laminated capacitors (Murata) | 302 | C04B35 (72%) | Murata |
| T11 | Lead-free piezoelectric ceramics | 254 | C04B35 (66%) | Guilin University of Electronic Technology |
| T12 | Potassium sodium niobate (KNN) piezoelectrics | 216 | C04B35 (91%) | Sichuan University |
| T13 | Glass-ceramic and LTCC dielectrics | 193 | C04B35 (47%) | Murata |
| T14 | Ceramic packages and semiconductor modules | 188 | H01L23 (46%) | Hitachi Metals |
| T15 | Dielectric porcelain microstructure (Kyocera) | 175 | C04B35 (50%) | Kyocera |
| T16 | Semiconducting ceramic compositions | 169 | C04B35 (75%) | Hitachi Metals |
| T17 | Ionic-conducting and other functional ceramics | 144 | C04B35 (31%) | Osram Opto Semiconductors |
| T18 | Ceramic dielectric filters and metallization | 137 | H01P1 (47%) | Dalian Haiwai Huasheng Electronics |
| T19 | MLCC dielectric compositions (Samsung) | 132 | C04B35 (42%) | Samsung Electro-Mechanics |
| T20 | Dielectric porcelain compositions (TDK) | 127 | C04B35 (90%) | TDK |
| T21 | Strontium titanate and BST dielectrics | 125 | C04B35 (81%) | Tianjin University |
| T22 | Ceramic insulation for wires and cables | 121 | H01B3 (23%) | Siemens |

## References
