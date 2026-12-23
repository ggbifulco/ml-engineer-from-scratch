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

Impari a scegliere il modello più semplice che risolve il problema, a non farti ingannare dalle metriche e a costruire tutto quello che serve per tenerlo in produzione: dati, deploy, esperimenti, monitoraggio.

- **Prima scrivi il codice, poi usi il framework.** Ogni tecnica parte da poche righe di Python leggibile. Solo dopo vedi come si fa in produzione.
- **Ogni esercizio ha i suoi test.** Tu scrivi le funzioni, i test ti dicono se sono corrette. Per tutti e 27 gli esercizi c'è anche la soluzione.
- **Non servono né GPU né API key.** Tutte le lezioni e tutti gli esercizi girano su un normale portatile.
- **Si parla anche di quello che va storto.** Ogni lezione spiega gli errori più comuni nei progetti reali.

<img src="assets/result.it.svg" alt="Il risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 6, su pagamenti simulati. Il modello è sempre lo stesso: cambia solo la soglia oltre la quale decidi di intervenire.</sub>

## Per iniziare

Se vuoi provare senza installare niente, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/01-numpy-vectors/lesson.ipynb). Per lavorare sul tuo computer ti serve Python 3.11 o una versione successiva:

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
stages/01-hands-on-maths/01-numpy-vectors/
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

<img src="assets/roadmap.it.svg" alt="I sei moduli del corso" width="100%">

Il corso richiede circa 31 ore per le lezioni e 90 per i progetti. Prerequisiti: Python di base; un po' di SQL aiuta.

### 1. La matematica che serve

Quattro concetti matematici che stanno alla base di quasi tutti gli algoritmi.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 1 | [NumPy: ragionare per vettori](stages/01-hands-on-maths/01-numpy-vectors/README.it.md) | Shape, broadcasting e operazioni vettoriali: le basi per leggere e scrivere qualsiasi codice di machine learning. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/01-numpy-vectors/lesson.ipynb) |
| 2 | [L'algebra lineare che si usa davvero](stages/01-hands-on-maths/02-linear-algebra/README.it.md) | Matrici come trasformazioni, proiezioni e SVD: che cosa conserva un modello e che cosa butta via. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/02-linear-algebra/lesson.ipynb) |
| 3 | [La probabilità che serve nel machine learning](stages/01-hands-on-maths/03-probability-for-ml/README.it.md) | Verosimiglianza, entropia e cross-entropy: da dove arrivano le loss che usi tutti i giorni. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/03-probability-for-ml/lesson.ipynb) |
| 4 | [Gradienti e autodiff da zero](stages/01-hands-on-maths/04-gradients-autodiff/README.it.md) | Un motore di differenziazione automatica in 50 righe, basato sullo stesso principio di PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/04-gradients-autodiff/lesson.ipynb) |

**Progetto: [Comprimere immagini e filtrare lo spam](stages/01-hands-on-maths/README.it.md).** Due tool da riga di comando scritti senza librerie di ML: uno comprime le immagini con la SVD, l'altro riconosce lo spam con naive Bayes.

### 2. Machine learning classico

I modelli che risolvono la maggior parte dei problemi aziendali.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 5 | [Regressione lineare fatta bene](stages/02-classic-models/05-linear-regression/README.it.md) | Il modello più semplice, la regolarizzazione e cosa si impara guardando i residui. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/05-linear-regression/lesson.ipynb) |
| 6 | [Regressione logistica e scelta della soglia](stages/02-classic-models/06-logistic-regression/README.it.md) | Dalla probabilità alla decisione: la soglia dipende dai costi, non è sempre 0,5. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/06-logistic-regression/lesson.ipynb) |
| 7 | [Alberi decisionali e gradient boosting](stages/02-classic-models/07-gradient-boosting/README.it.md) | Ogni albero corregge gli errori dei precedenti: è il metodo da battere sui dati tabellari. | 85&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/07-gradient-boosting/lesson.ipynb) |
| 8 | [Clustering e PCA: lavorare senza etichette](stages/02-classic-models/08-clustering-pca/README.it.md) | Trovare una struttura nei dati e capire quando te la stai immaginando. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/08-clustering-pca/lesson.ipynb) |

**Progetto: [Churn prediction: quali clienti chiamare](stages/02-classic-models/README.it.md).** Un modello che indica chi contattare, tenendo conto di quanto costa una telefonata e di quanto vale ogni cliente.

### 3. Valutare bene un modello

Split, metriche e calibrazione: è qui che si vede la differenza tra un principiante e un professionista.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 9 | [Dividere i dati ed evitare il leakage](stages/03-not-being-fooled/09-data-splits-leakage/README.it.md) | Perché un modello perfetto in laboratorio può fallire il primo giorno. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/09-data-splits-leakage/lesson.ipynb) |
| 10 | [Scegliere la metrica giusta](stages/03-not-being-fooled/10-classification-metrics/README.it.md) | Precision, recall, ROC e PR: la metrica si decide prima del modello. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/10-classification-metrics/lesson.ipynb) |
| 11 | [Classi sbilanciate e calibrazione](stages/03-not-being-fooled/11-calibration-imbalance/README.it.md) | Pesi, resampling e calibrazione: quando 0,8 vuol dire davvero 80%. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/11-calibration-imbalance/lesson.ipynb) |
| 12 | [Feature engineering: costruire feature utili](stages/03-not-being-fooled/12-feature-engineering/README.it.md) | Categorie, date, aggregati e target encoding, senza introdurre leakage. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/12-feature-engineering/lesson.ipynb) |
| 13 | [Previsioni su serie temporali](stages/03-not-being-fooled/13-time-series/README.it.md) | Baseline ingenue, walk-forward validation e lag feature. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/13-time-series/lesson.ipynb) |

**Progetto: [Verificare il modello di qualcun altro](stages/03-not-being-fooled/README.it.md).** Scegli un notebook pubblico molto votato, controlla se i risultati reggono e pubblica la tua analisi, con rispetto per chi l'ha scritto.

### 4. Le basi del deep learning

Reti neurali, attention e un metodo per capire che cosa non va quando un modello non impara.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 14 | [Una rete neurale completa in NumPy](stages/04-essential-deep-learning/14-neural-network/README.it.md) | Forward, backpropagation e training su dati non lineari, senza usare framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/14-neural-network/lesson.ipynb) |
| 15 | [Il training loop in PyTorch, riga per riga](stages/04-essential-deep-learning/15-pytorch-training-loop/README.it.md) | Dataset, loop, validation e checkpoint: la struttura che riuserai in ogni progetto. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/15-pytorch-training-loop/lesson.ipynb) |
| 16 | [Cosa fare quando la rete non impara](stages/04-essential-deep-learning/16-training-debugging/README.it.md) | Un metodo di debug: dal singolo batch alle curve, un controllo alla volta. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/16-training-debugging/lesson.ipynb) |
| 17 | [Embedding: rappresentare il significato con i vettori](stages/04-essential-deep-learning/17-embeddings/README.it.md) | Come si ricavano dal contesto, come si confrontano e come si usano per la ricerca semantica. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/17-embeddings/lesson.ipynb) |
| 18 | [L'attention, un tensore alla volta](stages/04-essential-deep-learning/18-attention/README.it.md) | Query, key, value, maschera causale e multi-head: il meccanismo al centro di ogni transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/18-attention/lesson.ipynb) |

**Progetto: [Tre classificatori di testo a confronto](stages/04-essential-deep-learning/README.it.md).** TF-IDF con regressione logistica, embedding con classificatore lineare, transformer con fine-tuning: chi vince, e a che costo?

### 5. Dal modello alla produzione

Pipeline riproducibili, experiment tracking e un'API affidabile.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 19 | [Dal notebook alla pipeline](stages/05-from-model-to-system/19-ml-pipelines/README.it.md) | Step riproducibili, dati validati e un solo artefatto da portare in produzione. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/19-ml-pipelines/lesson.ipynb) |
| 20 | [Experiment tracking e confronti affidabili](stages/05-from-model-to-system/20-experiment-tracking/README.it.md) | Tracciare le prove, cercare gli iperparametri e confrontare i modelli tenendo conto dell'incertezza. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/20-experiment-tracking/lesson.ipynb) |
| 21 | [Esporre un modello con un'API](stages/05-from-model-to-system/21-model-serving/README.it.md) | Schemi, test, container e deploy da cui si può sempre tornare indietro. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/21-model-serving/lesson.ipynb) |
| 22 | [Training-serving skew: quando offline e produzione non coincidono](stages/05-from-model-to-system/22-training-serving-skew/README.it.md) | Una sola definizione per ogni feature, calcolata con i dati disponibili in quel momento. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/22-training-serving-skew/lesson.ipynb) |

**Progetto: [Un servizio di ML completo](stages/05-from-model-to-system/README.it.md).** Dai dati grezzi all'API in un container: un comando per il training, uno per il deploy e uno per il rollback.

### 6. Monitorare e migliorare

Come dimostrare che il modello è utile, accorgersi quando peggiora e farlo crescere.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 23 | [A/B test per i modelli](stages/06-keeping-it-alive/23-ab-testing/README.it.md) | Dimensione del campione, metriche di controllo e trappole statistiche. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/23-ab-testing/lesson.ipynb) |
| 24 | [Drift: quando i dati cambiano](stages/06-keeping-it-alive/24-drift-monitoring/README.it.md) | Tenere sotto controllo input, output e prestazioni prima che se ne accorgano gli utenti. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/24-drift-monitoring/lesson.ipynb) |
| 25 | [CI/CD per il machine learning](stages/06-keeping-it-alive/25-ci-cd-ml/README.it.md) | Testare codice, dati e modello, e fare deploy sapendo di poter tornare indietro. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/25-ci-cd-ml/lesson.ipynb) |
| 26 | [Quantizzazione: gli stessi pesi in meno bit](stages/06-keeping-it-alive/26-quantization/README.it.md) | Scale, zero point e calibrazione per avere modelli più piccoli e veloci. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/26-quantization/lesson.ipynb) |
| 27 | [Training su più GPU](stages/06-keeping-it-alive/27-distributed-training/README.it.md) | Data parallelism, gradient accumulation e quando ne vale davvero la pena. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/27-distributed-training/lesson.ipynb) |

**Progetto: [Progetto finale: sei mesi di produzione in una settimana](stages/06-keeping-it-alive/README.it.md).** Simula sei mesi di traffico sul tuo servizio, fatti nascondere drift e guasti da un'altra persona e gestisci tutto come se fosse reale.

## Gli altri percorsi

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: Dai primi tensori agli agenti in produzione
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: Dai pixel a una telecamera che capisce quello che vede

Alcune lezioni fanno parte di più percorsi: se ne hai già completata una, puoi saltarla.

## Come contribuire

Hai trovato un errore o una frase poco chiara? [Apri una issue](https://github.com/ggbifulco/ml-engineer-from-scratch/issues/new/choose) oppure leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, lascia una stella alla repo: aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'idea di scrivere tutto da zero prima di usare i framework è ispirata ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Le lezioni, il codice e gli esercizi di questo corso sono originali.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
