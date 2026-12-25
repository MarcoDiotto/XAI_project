Il template (Typst e PDF sono identici come struttura) è una relazione accademica compatta in inglese (stile APA, ~1 pagina di scheletro) per *Explainable AI 2026/27* all'Università di Padova, articolata in **Abstract**, **6 sezioni numerate** (con sottosezioni in Research Gap, Methodology e Results) e **References** da `references.bib`.

Vista la mole di lavoro che avete già fatto (confronto tra modelli, pre/post fine-tuning, pulizia/correzione delle label, CAV/TCAV, controlli lessicali e di lunghezza, interventi su attivazioni, SAE, dose-response, matrici presenza/uso e analisi qualitativa dei quadranti), il template regge benissimo, ma va **riempito con una tesi chiara e con una sintesi rigorosa** (senza incollarci dentro i log di tutti i notebook).

---

## Cosa c'è nel template e come mappare il vostro lavoro

* **Titolo, autori, metadati:** aggiorna titolo del progetto, nomi (tu e Marco), matricole e verifica l'eventuale nota sul fine-tuning/label cleanup.


* **Abstract:** problema, gap, pipeline (CAV/TCAV + SAE + interventi/dose-response + confronto pre/post fine-tuning), risultato chiave (dissociazione tra decodificabilità lineare e uso causale, effetti più forti nei layer bassi/medi, shortcut lessicali/strutturali).


* **1. Introduction:** contesto XAI per classificatori testuali (sentiment/polarity) e perché non basta sapere che un concetto è "leggibile" nelle attivazioni.


* **2. Related Work:** letteratura su probing/CAV/TCAV, mechanistic interpretability con SAE, causal steering/activation patching e limiti dei controlli (lunghezza, confondenti lessicali).


* **3. Research Gap Discussion:**
* *3.1 Overview:* limiti noti (separabilità ≠ causalità, sensibilità a shortcut/lunghezza, densità vs sparsità, instabilità post-fine-tuning).


* *3.2 Identification & RQ:* gap mirato (confronto sistematico tra encoding e causalità attraverso architetture, fine-tuning e spazi d'intervento — CAV vs SAE) + domande di ricerca esplicite.




* **4. Methodology and Implementation:**
* *4.1 Overview:* dataset, modello/varianti (RoBERTa base/fine-tuned, DistilBERT base/label-cleaned/fine-tuned), layer sondati, definizione dei concetti (`has_negation`, `has_contrast`, `has_strong_polarity`), baseline/controlli (shuffled, lexical control, length-matched, random directions), metriche e protocollo di intervento (ablazione, clamping, dose-response, matrice presenza/uso).




* **5. Results and Analysis:**
* *5.1 Presentation:* tabelle sintetiche e figure chiave (meglio pochi grafici puliti: decay per layer, CAV vs SAE, dose-response/KL, matrice 2×2) + esempi rappresentativi dei quadranti.


* *5.2 Analysis:* interpretazione rispetto alle RQ, qualità delle spiegazioni, asimmetrie (resistant vs spurious, latenti superficiali vs semantici), punti di forza e limiti.




* **6. Conclusion:** contributi, messaggi principali, limiti e lavori futuri.


* **References:** `references.bib` allineato alle citazioni nel testo (attenzione a un piccolo refuso nel PDF estratto in 3.2 con `$Gap(s)$` non renderizzato come math).



---

## Cosa fare / cercare / scrivere (piano pratico)

1. **Allineare il perimetro narrativo (coerenza tra notebook):**
* Decidete in modo esplicito quali run entrano nel report principale e quali in appendice/nota metodologica, mantenendo la separazione netta già scelta per le label corrette vs fine-tuning.


2. **Cercare e verificare le fonti per `references.bib`:**
* Paper fondativi su TCAV / CAV, probing lineare, SAE (dictionary learning / sparse autoencoders), activation steering/patching e studi su shortcut/spurious correlations in NLP.
* Controllare che ogni `@key` in Typst esista in `references.bib` e che il compilatore non lasci riferimenti orfani.




3. **Preparare gli asset visivi (pochi, ad alta densità informativa):**
* 1 tabella comparativa dei modelli/varianti e dei layer sondati.
* 2–3 figure: (a) separabilità/AUC vs effetto causale per profondità, (b) confronto interventi (CAV vs SAE / dose-response vs KL), (c) matrice presenza–uso o esempi dei 4 quadranti.


4. **Scrivere in due passate:**
* *Passata 1 (scheletro argomentativo):* RQ, definizioni operative, controlli e tabelle vuote con i nomi delle metriche.
* *Passata 2 (riempimento e snellimento):* inserire i commenti già armonizzati nello stile di Marco (senza ripetere muri di numeri già in tabella) e curare la transizione tra sezioni.



---

## Piccole attenzioni tecniche sul file Typst

* Nel template il commento dice `~ doublespacing` con `leading: 1.2em`, ma con tabelle e figure controllate il budget di pagine (se c'è un limite del corso, verificatelo prima di espandere troppo il testo).


* Verificate che `report.typ` punti effettivamente al `references.bib` che userete in compilazione.



Volete partire prima dalla bozza di **Research Questions + struttura delle tabelle/figure per la Sezione 4–5**, oppure dalla compilazione di **`references.bib`**?