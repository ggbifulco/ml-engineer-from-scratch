[ML Engineer from scratch](../../README.it.md)

# Modulo 1: La matematica che serve

*Livello: Fondamenta.* La matematica alla base di quasi tutti gli algoritmi, spiegata da zero: vettori e matrici, funzioni, derivate, probabilità, statistica, ottimizzazione. Poi Git e i test, che ti serviranno in ogni progetto.

[English](README.md) · Italiano

## Lezioni

- **1. [Vettori, matrici e NumPy](01-numpy-vectors/README.it.md)** (120 min): Come si trasformano le cose in numeri, come si misura quanto si somigliano e come si fanno milioni di calcoli in pochi millesimi di secondo.
- **2. [Algebra lineare: che cosa fa una matrice](02-linear-algebra/README.it.md)** (150 min): Una matrice trasforma i vettori: li allunga, li ruota, li schiaccia. Capire come lo fa ti serve per leggere qualsiasi modello, e anche per comprimere una foto.
- **3. [Funzioni, esponenziali e logaritmi](03-functions-exp-log/README.it.md)** (120 min): Che cos'è una funzione, perché le cose che raddoppiano ci ingannano, a che cosa servono i logaritmi e come fa un modello a trasformare punteggi in probabilità.
- **4. [Derivate, gradienti e chain rule](04-derivatives-chain-rule/README.it.md)** (150 min): Come si misura l'effetto di una piccola modifica, e come lo si segue attraverso tante funzioni in fila. È la matematica che permette a un modello di imparare.
- **5. [Probabilità: ragionare con l'incertezza](05-probability-for-ml/README.it.md)** (140 min): Distribuzioni, valore atteso, probabilità condizionata e teorema di Bayes, fino a scrivere un filtro antispam e a capire come un LLM sceglie la parola successiva.
- **6. [Statistica: capire se un risultato è vero o è un caso](06-statistics-for-ml/README.it.md)** (140 min): Media e mediana, variabilità, correlazione, intervalli di confidenza. E la domanda che ti farai sempre: il nuovo modello è davvero migliore, o ha avuto fortuna?
- **7. [Entropia e cross-entropy: misurare la sorpresa](07-entropy-cross-entropy/README.it.md)** (130 min): Quanto ci sorprende un evento, quanto è incerta una situazione e quanto costa fare previsioni sbagliate. Da qui nasce la loss usata per addestrare quasi tutti i modelli.
- **8. [Backpropagation e autograd da zero](08-gradients-autodiff/README.it.md)** (170 min): Costruisci in cento righe il motore che calcola i gradienti da solo, lo stesso che sta dentro PyTorch, e lo usi per addestrare la tua prima piccola rete.
- **9. [Ottimizzazione: dal gradient descent ad Adam](09-optimization/README.it.md)** (150 min): Sai calcolare il gradiente. Ora impari a usarlo bene: quanto deve essere lungo il passo, perché si usano pochi esempi alla volta e che cosa fa Adam, il metodo più usato per addestrare i modelli.
- **10. [Git, ambienti e test: lavorare senza paura di rompere tutto](10-git-testing/README.it.md)** (150 min): Gli attrezzi che ogni progetto dà per scontati. Scopri come Git riconosce i file, risolvi un conflitto, scrivi i primi test e trovi in 6 controlli il commit che ha rotto tutto, su 60.

## Progetto: Comprimere immagini e filtrare lo spam

Due tool da riga di comando scritti senza librerie di ML: uno comprime le immagini con la SVD, l'altro riconosce lo spam con naive Bayes.

Circa 8 ore. **Hai finito quando:**

- [ ] Hai confrontato compressione e qualità su tre immagini
- [ ] Per ogni decisione il filtro mostra le parole che hanno pesato di più
- [ ] Ci sono test automatici per i casi limite
