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

Impari a scegliere il modello più semplice che funziona, a non farti ingannare dai numeri e a costruire il sistema che lo tiene vivo: dati, rilasci, esperimenti, monitoraggio.

- **Prima costruisci, poi usi lo strumento.** Ogni tecnica nasce come Python breve e leggibile. Poi vedi come si fa in produzione.
- **Ogni esercizio ha i test.** Scrivi le funzioni, i test ti dicono se reggono. Tutti e 27 hanno una soluzione.
- **Niente GPU, niente API key.** Lezioni ed esercizi girano tutti su un portatile.
- **Errori compresi.** Ogni lezione dice dove la tecnica si rompe nella realtà.

<img src="assets/result.it.svg" alt="Risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 6, su pagamenti simulati. Il modello resta lo stesso: cambia solo il punto in cui decidi di agire.</sub>

## Inizia

Per provare senza installare nulla, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/01-numpy-vectors/lesson.ipynb). Sul tuo computer, con Python 3.11 o successivo:

```bash
git clone https://github.com/ggbifulco/ml-engineer-from-scratch.git
cd ml-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## Come funziona una lezione

```text
stages/01-hands-on-maths/01-numpy-vectors/
├── README.it.md      perché serve, come funziona, dove si rompe, quiz
├── lesson.py         il codice della lezione, pronto da eseguire
├── lesson.ipynb      la stessa lezione come notebook
├── exercise.py       tocca a te: firme e istruzioni
├── test_exercise.py  ti dice se funziona
└── solution.py       per dopo
```

| Comando | Cosa fa |
|---|---|
| `python learn.py` | Mostra i tuoi progressi |
| `python learn.py next` | Ti dice cosa fare adesso |
| `python learn.py run 5` | Esegue il codice della lezione 5 |
| `python learn.py check 5` | Verifica il tuo esercizio 5 e lo spunta quando passa |
| `pytest --solution` | Verifica tutte le soluzioni |

## Programma

<img src="assets/roadmap.it.svg" alt="Le sei tappe del corso" width="100%">

Circa 31 ore di lezioni e 90 di progetti. Cosa devi già sapere: Python di base, un po' di SQL aiuta.

### 1. Matematica con le mani

Le quattro idee matematiche che spiegano quasi ogni algoritmo.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 1 | [Pensare in vettori con NumPy](stages/01-hands-on-maths/01-numpy-vectors/README.it.md) | Shape, broadcasting e operazioni vettoriali: la grammatica in cui è scritto tutto il resto. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/01-numpy-vectors/lesson.ipynb) |
| 2 | [Algebra lineare che si usa davvero](stages/01-hands-on-maths/02-linear-algebra/README.it.md) | Matrici come trasformazioni, proiezioni e SVD: cosa conserva un modello e cosa butta via. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/02-linear-algebra/lesson.ipynb) |
| 3 | [Probabilità per chi addestra modelli](stages/01-hands-on-maths/03-probability-for-ml/README.it.md) | Verosimiglianza, entropia e cross-entropy: da dove vengono le loss che usi ogni giorno. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/03-probability-for-ml/lesson.ipynb) |
| 4 | [Gradienti e autodiff da zero](stages/01-hands-on-maths/04-gradients-autodiff/README.it.md) | Un motore di derivazione automatica in 50 righe: lo stesso principio di PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/04-gradients-autodiff/lesson.ipynb) |

**Progetto: [Compressore di immagini e filtro antispam](stages/01-hands-on-maths/README.it.md).** Due strumenti da riga di comando senza librerie di ML: uno comprime con la SVD, l'altro classifica messaggi con Bayes.

### 2. Modelli classici

Il repertorio che risolve la maggior parte dei problemi aziendali.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 5 | [Regressione lineare, sul serio](stages/02-classic-models/05-linear-regression/README.it.md) | Il modello più semplice, la regolarizzazione e l'arte di leggere i residui. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/05-linear-regression/lesson.ipynb) |
| 6 | [Regressione logistica e soglie di decisione](stages/02-classic-models/06-logistic-regression/README.it.md) | Dalla probabilità all'azione: la soglia è una scelta di costo, non 0,5. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/06-logistic-regression/lesson.ipynb) |
| 7 | [Alberi e gradient boosting](stages/02-classic-models/07-gradient-boosting/README.it.md) | Un albero corregge l'altro: il metodo da battere sui dati tabellari. | 85&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/07-gradient-boosting/lesson.ipynb) |
| 8 | [Clustering e PCA senza etichette](stages/02-classic-models/08-clustering-pca/README.it.md) | Trovare struttura nei dati, e capire quando te la stai inventando. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/08-clustering-pca/lesson.ipynb) |

**Progetto: [Previsione di abbandono con una decisione vera](stages/02-classic-models/README.it.md).** Un modello che dice chi contattare, tenendo conto di quanto costa ogni telefonata e quanto vale ogni cliente.

### 3. Non farsi ingannare

Valutazione onesta, il vero confine tra principianti e professionisti.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 9 | [Dividere i dati e fermare il leakage](stages/03-not-being-fooled/09-data-splits-leakage/README.it.md) | Perché un modello perfetto in laboratorio fallisce il primo giorno. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/09-data-splits-leakage/lesson.ipynb) |
| 10 | [Metriche che rispondono alla domanda giusta](stages/03-not-being-fooled/10-classification-metrics/README.it.md) | Precision, recall, ROC e PR: scegliere il numero prima del modello. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/10-classification-metrics/lesson.ipynb) |
| 11 | [Classi rare e probabilità oneste](stages/03-not-being-fooled/11-calibration-imbalance/README.it.md) | Pesi, campionamento e calibrazione: quando 0,8 vuol dire davvero 80%. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/11-calibration-imbalance/lesson.ipynb) |
| 12 | [Costruire feature che valgono](stages/03-not-being-fooled/12-feature-engineering/README.it.md) | Categorie, date, aggregati e target encoding senza imbrogliare. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/12-feature-engineering/lesson.ipynb) |
| 13 | [Prevedere serie temporali](stages/03-not-being-fooled/13-time-series/README.it.md) | Riferimenti ingenui, validazione progressiva e feature di ritardo. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/13-time-series/lesson.ipynb) |

**Progetto: [Revisione di un modello altrui](stages/03-not-being-fooled/README.it.md).** Scegli un notebook pubblico molto votato, verifica se i risultati reggono e pubblica l'analisi con rispetto.

### 4. Deep learning essenziale

Reti, transformer e un metodo per capire perché non imparano.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 14 | [Una rete neurale completa in NumPy](stages/04-essential-deep-learning/14-neural-network/README.it.md) | Forward, backprop e addestramento su dati non lineari, senza framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/14-neural-network/lesson.ipynb) |
| 15 | [Il training loop in PyTorch, riga per riga](stages/04-essential-deep-learning/15-pytorch-training-loop/README.it.md) | Dataset, loop, validazione e checkpoint: lo scheletro che riuserai in ogni progetto. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/15-pytorch-training-loop/lesson.ipynb) |
| 16 | [Quando la rete non impara](stages/04-essential-deep-learning/16-training-debugging/README.it.md) | Un protocollo di diagnosi: dal singolo batch alle curve, un sospetto alla volta. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/16-training-debugging/lesson.ipynb) |
| 17 | [Embedding: il significato come posizione](stages/04-essential-deep-learning/17-embeddings/README.it.md) | Dal contesto ai vettori, dalla similarità alla ricerca semantica. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/17-embeddings/lesson.ipynb) |
| 18 | [L'attenzione, un tensore alla volta](stages/04-essential-deep-learning/18-attention/README.it.md) | Query, key, value, maschera causale e più teste: il cuore di ogni transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/18-attention/lesson.ipynb) |

**Progetto: [Classificatore di testi a confronto](stages/04-essential-deep-learning/README.it.md).** TF-IDF con regressione logistica, embedding più classificatore lineare, transformer adattato: chi vince, e a quale prezzo?

### 5. Dal modello al sistema

Pipeline ripetibili, esperimenti tracciati, un'API di cui fidarsi.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 19 | [Dal notebook alla pipeline](stages/05-from-model-to-system/19-ml-pipelines/README.it.md) | Passi riproducibili, dati validati e un solo artefatto da spostare. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/19-ml-pipelines/lesson.ipynb) |
| 20 | [Esperimenti che si possono difendere](stages/05-from-model-to-system/20-experiment-tracking/README.it.md) | Tracciamento, ricerca di iperparametri e confronti con incertezza. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/20-experiment-tracking/lesson.ipynb) |
| 21 | [Mettere un modello dietro un'API](stages/05-from-model-to-system/21-model-serving/README.it.md) | Contratti, test, container e rilasci che si possono annullare. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/21-model-serving/lesson.ipynb) |
| 22 | [Lo scarto tra training e produzione](stages/05-from-model-to-system/22-training-serving-skew/README.it.md) | Una sola definizione per ogni feature, calcolata al momento giusto. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/22-training-serving-skew/lesson.ipynb) |

**Progetto: [Servizio di previsione completo](stages/05-from-model-to-system/README.it.md).** Dalla sorgente dati all'API in un container: un solo comando per riaddestrare, uno per rilasciare, uno per tornare indietro.

### 6. Tenerlo vivo

Dimostrare che serve, accorgersi quando degrada, farlo crescere.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 23 | [A/B test per modelli](stages/06-keeping-it-alive/23-ab-testing/README.it.md) | Dimensione del campione, metriche guardiano e trappole statistiche. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/23-ab-testing/lesson.ipynb) |
| 24 | [Drift: accorgersi che il mondo è cambiato](stages/06-keeping-it-alive/24-drift-monitoring/README.it.md) | Sorvegliare ingressi, uscite e prestazioni prima che se ne accorgano gli utenti. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/24-drift-monitoring/lesson.ipynb) |
| 25 | [CI/CD per il machine learning](stages/06-keeping-it-alive/25-ci-cd-ml/README.it.md) | Testare codice, dati e modello, e rilasciare con un ritorno sicuro. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/25-ci-cd-ml/lesson.ipynb) |
| 26 | [Quantizzazione: gli stessi pesi in meno bit](stages/06-keeping-it-alive/26-quantization/README.it.md) | Scale, zero point e calibrazione per modelli più piccoli e veloci. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/26-quantization/lesson.ipynb) |
| 27 | [Addestrare su più GPU](stages/06-keeping-it-alive/27-distributed-training/README.it.md) | Parallelismo sui dati, accumulo dei gradienti e quando conviene davvero. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/27-distributed-training/lesson.ipynb) |

**Progetto: [Progetto finale: sei mesi in una settimana](stages/06-keeping-it-alive/README.it.md).** Simula sei mesi di traffico sul tuo servizio, con drift e guasti nascosti da un'altra persona, e gestiscilo come se fosse reale.

## Gli altri percorsi

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: Dal primo tensore agli agenti in produzione
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: Dal pixel alla telecamera che capisce

Alcune lezioni sono comuni a più percorsi: se ne hai già fatta una, saltala.

## Contribuire

Hai trovato un errore o una frase poco chiara? [Apri una segnalazione](https://github.com/ggbifulco/ml-engineer-from-scratch/issues/new/choose) o leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, una stella aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'approccio "prima costruisci" è ispirato ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Lezioni, codice ed esercizi qui sono stati scritti da capo.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
