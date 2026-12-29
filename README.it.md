<p align="center">
  <a href="https://futureintelligence.space/academy/paths/ml-engineer"><img src="assets/banner.svg" alt="ML Engineer from scratch" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/ggbifulco/ml-engineer-from-scratch/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ggbifulco/ml-engineer-from-scratch/tests.yml?branch=main&style=flat-square&label=tests&labelColor=0a0a0b" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-45d49a?style=flat-square&labelColor=0a0a0b" alt="Python 3.11+">
  <a href="#licenza"><img src="https://img.shields.io/badge/licenza-MIT%20%2B%20CC%20BY%204.0-45d49a?style=flat-square&labelColor=0a0a0b" alt="MIT + CC BY 4.0"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Italiano</b> &nbsp;|&nbsp; <a href="https://futureintelligence.space/academy/paths/ml-engineer">Leggilo sul sito</a> &nbsp;|&nbsp; <a href="#programma">Programma</a>
</p>

Impari a scegliere il modello più semplice che risolve il problema, a non farti ingannare dalle metriche e a costruire tutto quello che serve per tenerlo in produzione: dati, deploy, cloud, esperimenti, monitoraggio.

- **Prima scrivi il codice, poi usi il framework.** Ogni tecnica parte da poche righe di Python leggibile. Solo dopo vedi come si fa in produzione.
- **Ogni esercizio ha i suoi test.** Tu scrivi le funzioni, i test ti dicono se sono corrette. Per tutti e 59 gli esercizi c'è anche la soluzione.
- **Non servono né GPU né API key.** Tutte le lezioni e tutti gli esercizi girano su un normale portatile.
- **Si parla anche di quello che va storto.** Ogni lezione spiega gli errori più comuni nei progetti reali.

<img src="assets/result.it.svg" alt="Il risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 13, su pagamenti simulati. Il modello è sempre lo stesso: cambia solo la soglia oltre la quale decidi di intervenire.</sub>

## Per iniziare

Se vuoi provare senza installare niente, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/01-numpy-vectors/lesson.ipynb). Per lavorare sul tuo computer ti serve Python 3.11 o una versione successiva:

```bash
git clone https://github.com/ggbifulco/ml-engineer-from-scratch.git
cd ml-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## Com'è fatta una lezione

```text
stages/01-the-maths-you-need/01-numpy-vectors/
├── README.it.md      a cosa serve, come funziona, errori tipici, quiz
├── lesson.py         il codice della lezione, pronto da eseguire
├── lesson.ipynb      la stessa lezione in formato notebook
├── exercise.py       l'esercizio da completare
├── test_exercise.py  i test per verificare il tuo codice
└── solution.py       la soluzione, da guardare alla fine
```

| Comando | Che cosa fa |
|---|---|
| `python learn.py` | Mostra i tuoi progressi |
| `python learn.py next` | Ti dice qual è il prossimo passo |
| `python learn.py run 5` | Esegue il codice della lezione 5 |
| `python learn.py check 5` | Lancia i test sul tuo esercizio 5 e, se passano, lo segna come completato |
| `pytest --solution` | Lancia i test su tutte le soluzioni |

## Programma

<img src="assets/roadmap.it.svg" alt="Gli 11 moduli del corso" width="100%">

Il corso richiede circa 143 ore per le lezioni e 164 per i progetti. Prerequisiti: Python di base.

| Livello | Moduli | Parti da qui se |
|---|---|---|
| **Fondamenta** | 1-5 | parti da zero |
| **Professionista** | 6-10 | conosci le basi e vuoi costruire sistemi veri |
| **Senior** | 11 | lavori già nel settore e ti prepari a un ruolo senior |

Qualcosa lo sai già? Prova l'esercizio di una lezione con `python learn.py check N`: se lo superi, vai avanti.

### 1. La matematica che serve

*Livello: Fondamenta.* La matematica alla base di quasi tutti gli algoritmi, spiegata da zero: vettori e matrici, funzioni, derivate, probabilità, statistica, ottimizzazione. Poi Git e i test, che ti serviranno in ogni progetto.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 1 | [Vettori, matrici e NumPy](stages/01-the-maths-you-need/01-numpy-vectors/README.it.md) | Come si trasformano le cose in numeri, come si misura quanto si somigliano e come si fanno milioni di calcoli in pochi millesimi di secondo. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/01-numpy-vectors/lesson.ipynb) |
| 2 | [Algebra lineare: che cosa fa una matrice](stages/01-the-maths-you-need/02-linear-algebra/README.it.md) | Una matrice trasforma i vettori: li allunga, li ruota, li schiaccia. Capire come lo fa ti serve per leggere qualsiasi modello, e anche per comprimere una foto. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/02-linear-algebra/lesson.ipynb) |
| 3 | [Funzioni, esponenziali e logaritmi](stages/01-the-maths-you-need/03-functions-exp-log/README.it.md) | Che cos'è una funzione, perché le cose che raddoppiano ci ingannano, a che cosa servono i logaritmi e come fa un modello a trasformare punteggi in probabilità. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/03-functions-exp-log/lesson.ipynb) |
| 4 | [Derivate, gradienti e chain rule](stages/01-the-maths-you-need/04-derivatives-chain-rule/README.it.md) | Come si misura l'effetto di una piccola modifica, e come lo si segue attraverso tante funzioni in fila. È la matematica che permette a un modello di imparare. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/04-derivatives-chain-rule/lesson.ipynb) |
| 5 | [Probabilità: ragionare con l'incertezza](stages/01-the-maths-you-need/05-probability-for-ml/README.it.md) | Distribuzioni, valore atteso, probabilità condizionata e teorema di Bayes, fino a scrivere un filtro antispam e a capire come un LLM sceglie la parola successiva. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/05-probability-for-ml/lesson.ipynb) |
| 6 | [Statistica: capire se un risultato è vero o è un caso](stages/01-the-maths-you-need/06-statistics-for-ml/README.it.md) | Media e mediana, variabilità, correlazione, intervalli di confidenza. E la domanda che ti farai sempre: il nuovo modello è davvero migliore, o ha avuto fortuna? | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/06-statistics-for-ml/lesson.ipynb) |
| 7 | [Entropia e cross-entropy: misurare la sorpresa](stages/01-the-maths-you-need/07-entropy-cross-entropy/README.it.md) | Quanto ci sorprende un evento, quanto è incerta una situazione e quanto costa fare previsioni sbagliate. Da qui nasce la loss usata per addestrare quasi tutti i modelli. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/07-entropy-cross-entropy/lesson.ipynb) |
| 8 | [Backpropagation e autograd da zero](stages/01-the-maths-you-need/08-gradients-autodiff/README.it.md) | Costruisci in cento righe il motore che calcola i gradienti da solo, lo stesso che sta dentro PyTorch, e lo usi per addestrare la tua prima piccola rete. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/08-gradients-autodiff/lesson.ipynb) |
| 9 | [Ottimizzazione: dal gradient descent ad Adam](stages/01-the-maths-you-need/09-optimization/README.it.md) | Sai calcolare il gradiente. Ora impari a usarlo bene: quanto deve essere lungo il passo, perché si usano pochi esempi alla volta e che cosa fa Adam, il metodo più usato per addestrare i modelli. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/09-optimization/lesson.ipynb) |
| 10 | [Git, ambienti e test: lavorare senza paura di rompere tutto](stages/01-the-maths-you-need/10-git-testing/README.it.md) | Gli attrezzi che ogni progetto dà per scontati. Scopri come Git riconosce i file, risolvi un conflitto, scrivi i primi test e trovi in 6 controlli il commit che ha rotto tutto, su 60. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/10-git-testing/lesson.ipynb) |

**Progetto: [Comprimere immagini e filtrare lo spam](stages/01-the-maths-you-need/README.it.md).** Due tool da riga di comando scritti senza librerie di ML: uno comprime le immagini con la SVD, l'altro riconosce lo spam con naive Bayes.

### 2. Machine learning classico

*Livello: Fondamenta.* Una mappa dei modi di imparare, poi i modelli che risolvono la maggior parte dei problemi aziendali.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 11 | [I modi di imparare: la mappa del machine learning](stages/02-classic-machine-learning/11-learning-types/README.it.md) | Supervised, unsupervised, semi-supervised, self-supervised, reinforcement: cinque parole per una sola domanda, da dove arriva la risposta giusta. Le metti alla prova su un nastro di pesche, e intanto costruisci i tuoi primi due modelli: k-NN e SVM. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/11-learning-types/lesson.ipynb) |
| 12 | [Regressione lineare: prevedere un numero](stages/02-classic-machine-learning/12-linear-regression/README.it.md) | Quanto vale una casa? Costruisci da zero il modello più semplice che ci sia, impari a leggere i suoi errori e scopri perché a volte conviene tenerlo a freno. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/12-linear-regression/lesson.ipynb) |
| 13 | [Regressione logistica: dalla probabilità alla decisione](stages/02-classic-machine-learning/13-logistic-regression/README.it.md) | Questo pagamento è una frode? Trasformi un punteggio in una probabilità, addestri il modello da zero e scopri che la soglia giusta non è 0,5: dipende da quanto costa sbagliare. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/13-logistic-regression/lesson.ipynb) |
| 14 | [Alberi decisionali, random forest e gradient boosting](stages/02-classic-machine-learning/14-gradient-boosting/README.it.md) | Una serie di domande a risposta sì o no, ripetuta centinaia di volte: è il metodo da battere quando i dati stanno in una tabella. Lo costruisci da zero, un albero alla volta. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/14-gradient-boosting/lesson.ipynb) |
| 15 | [Clustering e PCA: trovare gruppi senza etichette](stages/02-classic-machine-learning/15-clustering-pca/README.it.md) | Che tipi di clienti abbiamo? Nessuno ha scritto la risposta nei dati. Costruisci k-means e PCA da zero e impari a capire quando i gruppi esistono davvero e quando te li stai immaginando. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/15-clustering-pca/lesson.ipynb) |

**Progetto: [Churn prediction: quali clienti chiamare](stages/02-classic-machine-learning/README.it.md).** Un modello che indica chi contattare, tenendo conto di quanto costa una telefonata e di quanto vale ogni cliente.

### 3. Valutare bene un modello

*Livello: Fondamenta.* Split, metriche, calibrazione, anomalie e spiegazioni: è qui che si vede la differenza tra un principiante e un professionista.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 16 | [Dividere i dati ed evitare il leakage](stages/03-evaluating-a-model-properly/16-data-splits-leakage/README.it.md) | Un modello può prendere 100% nei tuoi test e fallire il primo giorno di lavoro. Impari a dividere i dati in modo onesto e a scovare le informazioni che non dovevano esserci. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/16-data-splits-leakage/lesson.ipynb) |
| 17 | [Precision, recall e le altre metriche](stages/03-evaluating-a-model-properly/17-classification-metrics/README.it.md) | Un modello con il 98% di accuracy può essere inutile. Impari a leggere i quattro esiti possibili, a scegliere la metrica giusta per il problema e a scoprire i gruppi che la media nasconde. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/17-classification-metrics/lesson.ipynb) |
| 18 | [Classi rare e probabilità calibrate](stages/03-evaluating-a-model-properly/18-calibration-imbalance/README.it.md) | Se il modello dice 30%, succede davvero 30 volte su 100? Impari a controllarlo, a capire perché bilanciare le classi rovina le probabilità e a correggerle in tre modi. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/18-calibration-imbalance/lesson.ipynb) |
| 19 | [Feature engineering: dare al modello le domande giuste](stages/03-evaluating-a-model-properly/19-feature-engineering/README.it.md) | "200 euro" dice poco, "dieci volte la spesa abituale" dice quasi tutto. Impari a costruire feature che aiutano davvero: rapporti, date, categorie, medie nel tempo e valori mancanti. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/19-feature-engineering/lesson.ipynb) |
| 20 | [Serie temporali: prevedere i prossimi giorni](stages/03-evaluating-a-model-properly/20-time-series/README.it.md) | Quante pagnotte infornare la settimana prossima? Scomponi le vendite, costruisci un modello che batte la regola ingenua e trasformi la previsione in una decisione, con il suo margine di errore. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/20-time-series/lesson.ipynb) |
| 21 | [Anomaly detection: trovare quello che non dovrebbe esserci](stages/03-evaluating-a-model-properly/21-anomaly-detection/README.it.md) | Una pompa si rompe due volte l'anno, quindi di guasti da mostrare a un modello quasi non ce ne sono. Impari a riconoscere lo strano conoscendo bene il normale: soglie robuste, Mahalanobis, isolation forest, LOF e autoencoder, tutti alla prova sugli stessi quattro guasti. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/21-anomaly-detection/lesson.ipynb) |
| 22 | [Spiegare un modello: valori di Shapley, equità e regole](stages/03-evaluating-a-model-properly/22-explainability-fairness/README.it.md) | Una banca dice no a Marco e Marco chiede perché. Costruisci da zero i valori di Shapley, trovi che cosa cambierebbe la risposta e controlli se il modello tratta allo stesso modo gruppi diversi. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/22-explainability-fairness/lesson.ipynb) |

**Progetto: [Verificare il modello di qualcun altro](stages/03-evaluating-a-model-properly/README.it.md).** Scegli un notebook pubblico molto votato, controlla se i risultati reggono e pubblica la tua analisi, con rispetto per chi l'ha scritto.

### 4. I dati, dal database allo streaming

*Livello: Fondamenta.* Da dove arrivano i dati di un modello: SQL, tabelle troppo grandi per un computer solo ed eventi in tempo reale.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 23 | [SQL per il machine learning](stages/04-data-from-the-database-to-streaming/23-sql-for-ml/README.it.md) | I dati di un'azienda stanno in un database, non in un file CSV. Impari a unire tabelle senza gonfiare i numeri, a usare le window function e a costruire una tabella di training che non bara sul tempo. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/23-sql-for-ml/lesson.ipynb) |
| 24 | [Dati grandi: Spark e Databricks](stages/04-data-from-the-database-to-streaming/24-spark-databricks/README.it.md) | Quando i dati non stanno più in un computer, il lavoro si divide fra tanti. Costruisci in miniatura partizioni, shuffle, query pigre e una tabella con le versioni: le idee dietro Spark, Databricks e Delta Lake. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/24-spark-databricks/lesson.ipynb) |
| 25 | [Dati in tempo reale: Kafka e feature store](stages/04-data-from-the-database-to-streaming/25-streaming-features/README.it.md) | Una carta rubata viene usata sei volte in mezz'ora, e i dati di ieri notte non lo sanno. Costruisci un log di eventi, conteggi sugli ultimi minuti, la gestione dei ritardi e un feature store. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/25-streaming-features/lesson.ipynb) |

**Progetto: [Le stesse feature, ieri e adesso](stages/04-data-from-the-database-to-streaming/README.it.md).** Prendi un dataset pubblico di acquisti: calcola le feature con SQL per il training, poi ricalcolale un evento alla volta, come se arrivassero in diretta.

### 5. Le basi del deep learning

*Livello: Fondamenta.* Reti neurali, attention e un metodo per capire che cosa non va quando un modello non impara.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 26 | [La tua prima rete neurale completa](stages/05-deep-learning-basics/26-neural-network/README.it.md) | Metti insieme tutto il modulo: matrici, softmax, cross-entropy, backpropagation e mini-batch. Con il solo NumPy costruisci una rete che separa tre spirali intrecciate. | 180&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/26-neural-network/lesson.ipynb) |
| 27 | [Il training loop in PyTorch](stages/05-deep-learning-basics/27-pytorch-training-loop/README.it.md) | Cinque righe che si ripetono migliaia di volte: è così che impara quasi ogni rete neurale. Le scrivi una per una, aggiungi validation e checkpoint, e impari a riprendere un training interrotto. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/27-pytorch-training-loop/lesson.ipynb) |
| 28 | [La rete non impara: come trovare il problema](stages/05-deep-learning-basics/28-training-debugging/README.it.md) | Le reti neurali si rompono in silenzio: nessun errore, solo un modello mediocre. Impari sei controlli da fare sempre nello stesso ordine, e li metti alla prova su cinque reti difettose. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/28-training-debugging/lesson.ipynb) |
| 29 | [Reti convoluzionali e ricorrenti: immagini, segnali, sequenze](stages/05-deep-learning-basics/29-cnn-rnn/README.it.md) | Una rete densa non sa che due pixel sono vicini, né che ieri viene prima di oggi. Costruisci le due famiglie che lo sanno, vedi dove funzionano, dove dimenticano, e quando sceglierle ancora oggi al posto di un transformer. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/29-cnn-rnn/lesson.ipynb) |
| 30 | [Embedding: rappresentare il significato con i vettori](stages/05-deep-learning-basics/30-embeddings/README.it.md) | Come fa un computer a sapere che gatto e cane si assomigliano più di gatto e camion? Lo scopre dai testi, e tu costruisci il sistema che lo fa: prima contando le parole, poi con una piccola rete. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/30-embeddings/lesson.ipynb) |
| 31 | [Attention: come le parole si influenzano a vicenda](stages/05-deep-learning-basics/31-attention/README.it.md) | Il meccanismo al centro di tutti gli LLM, costruito un passo alla volta: query, key, value, maschera causale, multi-head, posizione e KV cache. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/31-attention/lesson.ipynb) |

**Progetto: [La rete che non impara](stages/05-deep-learning-basics/README.it.md).** Addestra una rete in PyTorch su immagini piccole, poi rompila apposta in cinque modi diversi e costruisci una guida per riconoscere ogni guasto dalle curve.

### 6. Modelli di linguaggio e raccomandazioni

*Livello: Professionista.* Adattare un modello già addestrato ai tuoi testi, cavarsela con poche etichette, misurare le sue risposte e consigliare la cosa giusta alla persona giusta.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 32 | [Fine-tuning di un transformer con Hugging Face](stages/06-language-models-and-recommendations/32-finetuning-transformers/README.it.md) | Hai 40 messaggi etichettati e cinque categorie. Partendo da zero un modello ne azzecca 39 su 100, partendo da uno che ha già letto migliaia di testi arriva a 96. Costruisci tutto il percorso, poi lo rifai con Hugging Face. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/32-finetuning-transformers/lesson.ipynb) |
| 33 | [Imparare con pochi dati etichettati](stages/06-language-models-and-recommendations/33-few-labels/README.it.md) | 1.297 immagini in archivio e il tempo di etichettarne 40. Il training normale si ferma al 75%. Con self-training, grafi, self-supervised learning e active learning, le stesse 40 etichette arrivano al 97,6%: quasi come averle tutte. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/33-few-labels/lesson.ipynb) |
| 34 | [Fine-tuning con LoRA](stages/06-language-models-and-recommendations/34-lora-finetuning/README.it.md) | Insegnare un comportamento nuovo a un modello già addestrato, modificando meno dell'1% dei suoi numeri. Costruisci LoRA da zero, lo confronti con il fine-tuning completo e capisci quando non serve. | 105&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/34-lora-finetuning/lesson.ipynb) |
| 35 | [Valutare un'applicazione LLM](stages/06-language-models-and-recommendations/35-llm-evals/README.it.md) | Hai cambiato il prompt: è migliorato o peggiorato? Impari a trasformare gli errori veri in controlli automatici, a usare un LLM come giudice senza farti ingannare e a decidere se pubblicare una nuova versione. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/35-llm-evals/lesson.ipynb) |
| 36 | [Sistemi di raccomandazione: scegliere che cosa mostrare](stages/06-language-models-and-recommendations/36-recommenders-ranking/README.it.md) | Seicento film, dieci posti sullo schermo. Costruisci un sistema che impara i gusti da chi ha visto cosa, funziona anche con i film appena usciti e non si fa ingannare dai clic. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/36-recommenders-ranking/lesson.ipynb) |

**Progetto: [Tre classificatori di testo a confronto](stages/06-language-models-and-recommendations/README.it.md).** TF-IDF con regressione logistica, embedding con classificatore lineare, transformer con fine-tuning: chi vince, e a che costo?

### 7. Reinforcement learning

*Livello: Professionista.* Imparare provando, senza la risposta giusta: dalle scelte ripetute di ogni giorno agli agenti con le reti neurali.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 37 | [Reinforcement learning: imparare provando](stages/07-reinforcement-learning/37-rl-basics/README.it.md) | Nessuno ti dice qual è la mossa giusta: provi, e scopri com'è andata. Scegli tra cinque trattorie, insegni a un robot ad arrivare alla ricarica senza cadere dalle scale e trovi quanti mazzi di rose comprare ogni sera. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/37-rl-basics/lesson.ipynb) |
| 38 | [Reinforcement learning con le reti neurali](stages/07-reinforcement-learning/38-deep-rl/README.it.md) | Una scopa in equilibrio su un carrello, e una rete neurale che impara a non farla cadere. Costruisci DQN, policy gradient e PPO, poi insegni all'agente i gusti di una persona a partire da 300 confronti: la stessa idea con cui si raffinano gli LLM. | 190&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/38-deep-rl/lesson.ipynb) |

**Progetto: [Un agente che gestisce il magazzino](stages/07-reinforcement-learning/README.it.md).** Scegli un negozio che conosci, simula vendite, consegne e merce che scade, poi allena un agente che decide ogni sera che cosa ordinare. Deve battere la regola che il negozio userebbe oggi.

### 8. Dal modello alla produzione

*Livello: Professionista.* Pipeline riproducibili, experiment tracking, un'API affidabile e controlli automatici a ogni modifica.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 39 | [Pipeline di training: dal notebook a un processo affidabile](stages/08-from-model-to-production/39-ml-pipelines/README.it.md) | Un modello va riaddestrato ogni mese, da qualcuno che non sei tu. Trasformi il notebook in sette passi che controllano i dati, si fermano se qualcosa non torna e pubblicano solo modelli migliori. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/39-ml-pipelines/lesson.ipynb) |
| 40 | [Esperimenti: tenerne traccia e confrontarli bene](stages/08-from-model-to-production/40-experiment-tracking/README.it.md) | Dopo trenta prove nessuno ricorda quale fosse la migliore, né perché. Costruisci un registro, impari a cercare le impostazioni con metodo e a distinguere un miglioramento vero da un colpo di fortuna. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/40-experiment-tracking/lesson.ipynb) |
| 41 | [Model serving: mettere un modello a disposizione di un'app](stages/08-from-model-to-production/41-model-serving/README.it.md) | Un modello salvato in un file non serve a nessuno. Costruisci un servizio che riceve richieste, rifiuta quelle sbagliate, prova una versione nuova senza rischi e torna indietro in pochi secondi. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/41-model-serving/lesson.ipynb) |
| 42 | [Training-serving skew: quando il modello vede dati diversi](stages/08-from-model-to-production/42-training-serving-skew/README.it.md) | Nel notebook il modello è ottimo, in produzione sbaglia. Il modello è lo stesso: sono cambiati i numeri che riceve. Impari da dove nascono le differenze e come scoprirle in un giorno. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/42-training-serving-skew/lesson.ipynb) |
| 43 | [Docker e CI/CD: pubblicare senza rompere niente](stages/08-from-model-to-production/43-docker-cicd/README.it.md) | Un'app AI cambia ogni settimana: codice, prompt, modello. Impari a impacchettarla perché funzioni ovunque e a costruire una pipeline che ferma da sola le versioni peggiorate. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/43-docker-cicd/lesson.ipynb) |

**Progetto: [Un servizio di ML completo](stages/08-from-model-to-production/README.it.md).** Dai dati grezzi all'API in un container: un comando per il training, uno per il deploy e uno per il rollback.

### 9. Il cloud

*Livello: Professionista.* Far girare training e modelli su computer a noleggio, con i permessi giusti e senza sorprese in fattura.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 44 | [Le basi del cloud: permessi, reti, segreti e costi](stages/09-the-cloud/44-cloud-basics/README.it.md) | Prima di mettere online qualcosa devi sapere chi può toccarlo, chi può raggiungerlo e quanto costa quando non lo usa nessuno. Costruisci in miniatura il controllo dei permessi, un firewall, i link a tempo e una bolletta con i prezzi veri. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/44-cloud-basics/lesson.ipynb) |
| 45 | [Deploy sul cloud: container, Kubernetes e Terraform](stages/09-the-cloud/45-cloud-deploy/README.it.md) | Dove far girare un'app AI, quante copie servono e chi le rimette in piedi quando cadono. Scrivi in miniatura il ciclo di Kubernetes, un autoscaler e il piano di Terraform, poi vedi quelli veri. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/45-cloud-deploy/lesson.ipynb) |
| 46 | [Piattaforme ML sul cloud: SageMaker, Azure ML e model registry](stages/09-the-cloud/46-ml-platforms-cloud/README.it.md) | Un notebook con GPU dimenticato acceso costa 1.285 dollari al mese. Ricostruisci in piccolo i quattro pezzi di ogni piattaforma, dal job di training all'endpoint, e impari a scegliere quello che costa meno. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/46-ml-platforms-cloud/lesson.ipynb) |

**Progetto: [Il tuo servizio, sul cloud](stages/09-the-cloud/README.it.md).** Porta sul cloud il servizio del modulo precedente: training su richiesta, registro dei modelli e API, con un tetto di spesa deciso prima di cominciare.

### 10. Monitorare e migliorare

*Livello: Professionista.* Come dimostrare che il modello è utile, con o senza un esperimento, accorgersi quando peggiora e aggiornarlo senza rischi.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 47 | [A/B test: il modello nuovo serve davvero?](stages/10-monitoring-and-improving/47-ab-testing/README.it.md) | Un modello più accurato può far guadagnare meno. L'unico modo per saperlo è provarlo su metà degli utenti. Impari a farlo bene: quante persone servono, quanto aspettare e come non illudersi. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/47-ab-testing/lesson.ipynb) |
| 48 | [Causal inference: misurare un effetto senza A/B test](stages/10-monitoring-and-improving/48-causal-inference/README.it.md) | Chi riceve il coupon spende di più. Ma è merito del coupon? Impari a distinguere causa e correlazione quando non puoi fare un esperimento, con quattro metodi, i controlli che li smentiscono e i loro limiti. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/48-causal-inference/lesson.ipynb) |
| 49 | [Drift: accorgersi che il mondo è cambiato](stages/10-monitoring-and-improving/49-drift-monitoring/README.it.md) | Un modello non si rompe: invecchia. I clienti cambiano, i prezzi salgono, i truffatori imparano. Costruisci un sistema che se ne accorge in tempo, senza svegliarti ogni notte per niente. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/49-drift-monitoring/lesson.ipynb) |
| 50 | [CI/CD per il machine learning: rilasciare senza paura](stages/10-monitoring-and-improving/50-ci-cd-ml/README.it.md) | Un modello può avere una metrica migliore e comportarsi peggio. Costruisci i controlli automatici che lo scoprono prima dei clienti: test sul codice, sul comportamento, sui gruppi e sulla versione esatta. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/50-ci-cd-ml/lesson.ipynb) |
| 51 | [MLOps: tenere in vita un modello per anni](stages/10-monitoring-and-improving/51-mlops/README.it.md) | Mettere online un modello è l'inizio. Costruisci in piccolo il ciclo completo: versioni di dati e modelli, regole per riaddestrare, promozione, rollback e il percorso all'indietro da una risposta ai dati. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/51-mlops/lesson.ipynb) |
| 52 | [Quantizzazione: modelli più piccoli](stages/10-monitoring-and-improving/52-quantization/README.it.md) | Un modello che occupa 16 GB può stare in 4, quasi senza perdere qualità. Vedi come si arrotondano milioni di pesi, perché un solo numero può rovinare tutto e come si rimedia. | 95&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/52-quantization/lesson.ipynb) |

**Progetto: [Sei mesi di produzione in una settimana](stages/10-monitoring-and-improving/README.it.md).** Simula sei mesi di traffico sul tuo servizio, fatti nascondere drift e guasti da un'altra persona e gestisci tutto come se fosse reale.

### 11. Verso un ruolo senior

*Livello: Senior.* Preparazione a ruoli senior: leggere un paper con occhio critico, capire come si addestrano i modelli grandi, mantenere una promessa di servizio, progettare un sistema intero e far accettare una decisione.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 53 | [Leggere un paper e rifarne l'esperimento](stages/11-towards-a-senior-role/53-reading-papers/README.it.md) | Ogni settimana esce un metodo che batte tutti. Impari a capire in cinque minuti se ti serve, a rifarne l'esperimento con dieci semi, a smontarlo pezzo per pezzo e a scoprire quanto resta con un confronto leale. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/53-reading-papers/lesson.ipynb) |
| 54 | [Training distribuito: quando una GPU non basta](stages/11-towards-a-senior-role/54-distributed-training/README.it.md) | Il modello non entra in memoria, oppure il training dura un mese. Scopri dove finiscono i gigabyte, come si divide il lavoro tra più GPU e perché con il doppio delle schede non vai al doppio della velocità. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/54-distributed-training/lesson.ipynb) |
| 55 | [Addestrare un modello grande: budget, dati, guasti](stages/11-towards-a-senior-role/55-large-model-training/README.it.md) | Un training da settimane si può provare una volta sola. Impari a prevederne il risultato con run piccoli, a ripulire i dati dai doppioni, a salvare al momento giusto e a ripartire esattamente da dove eri. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/55-large-model-training/lesson.ipynb) |
| 56 | [Profiling: dove finiscono tempo e memoria, su CPU e GPU](stages/11-towards-a-senior-role/56-profiling-performance/README.it.md) | Prima di ottimizzare si misura. Costruisci un profiler, scopri perché la stessa somma può essere dieci volte più lenta, che cosa frena davvero una GPU e come si misura senza farsi ingannare. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/56-profiling-performance/lesson.ipynb) |
| 57 | [Affidabilità: promesse misurabili, carico e incidenti](stages/11-towards-a-senior-role/57-reliability-slo/README.it.md) | Un servizio che funziona non basta: deve continuare a funzionare. Fissi un obiettivo, costruisci allarmi che suonano solo quando serve, trovi il punto in cui il sistema crolla e impari da un guasto. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/57-reliability-slo/lesson.ipynb) |
| 58 | [Progettare un sistema ML dall'inizio alla fine](stages/11-towards-a-senior-role/58-ml-system-design/README.it.md) | «Vogliamo bloccare le frodi con l'AI.» Da dove cominci? Un metodo in otto passi, con i conti da fare a ogni passo, applicato a due casi completi. È anche la domanda che fanno ai colloqui. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/58-ml-system-design/lesson.ipynb) |
| 59 | [Guidare un progetto tecnico: decidere, scrivere, far crescere](stages/11-towards-a-senior-role/59-technical-leadership/README.it.md) | La parte del lavoro senior che non è codice. Stimi con onestà, scegli tra costruire e comprare con i numeri, scrivi un design doc, fai code review utili e trovi i punti in cui la squadra dipende da una persona sola. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/59-technical-leadership/lesson.ipynb) |

**Progetto: [Progetto finale: un antifrode da salvare](stages/11-towards-a-senior-role/project/README.it.md).** Erediti un sistema antifrode già online. Il training promette più di quanto il modello mantiene, l'allarme non suona mai e un modello sbagliato può andare online di venerdì sera. Ci sono dodici guasti: trovali con le misure, riparali e difendi le tue scelte.

## Gli altri percorsi

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: Dal primo vettore a un prodotto AI online
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: Dai pixel a una telecamera che capisce quello che vede

Alcune lezioni fanno parte di più percorsi: se ne hai già completata una, puoi saltarla.

## Come contribuire

Hai trovato un errore o una frase poco chiara? [Apri una issue](https://github.com/ggbifulco/ml-engineer-from-scratch/issues/new/choose) oppure leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, lascia una stella alla repo: aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'idea di scrivere tutto da zero prima di usare i framework è ispirata ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Le lezioni, il codice e gli esercizi di questo corso sono originali.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
