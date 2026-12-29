[ML Engineer from scratch](../../../README.it.md) / [Le basi del deep learning](../README.it.md)

# Embedding: rappresentare il significato con i vettori

Come fa un computer a sapere che gatto e cane si assomigliano più di gatto e camion? Lo scopre dai testi, e tu costruisci il sistema che lo fa: prima contando le parole, poi con una piccola rete.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/30-embeddings/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/embeddings)

## A cosa serve

Cerchi "come cambio la password" nel centro assistenza di un sito. L'articolo che ti serve esiste, ma si intitola "Reimpostare le credenziali di accesso". Nemmeno una parola in comune, e una ricerca tradizionale non lo trova.

Per un computer le parole sono solo etichette. "Password" e "credenziali" sono diverse quanto "password" e "melanzana". Tu sai che le prime due parlano della stessa cosa, ma come si fa a spiegarlo a una macchina?

La risposta è una delle idee più belle dell'intelligenza artificiale: **rappresentare ogni parola con un vettore, in modo che parole con un significato simile abbiano vettori vicini**. Questo vettore si chiama **embedding**. A quel punto "si assomigliano?" smette di essere una domanda filosofica e diventa un calcolo: la cosine similarity che hai già incontrato nella prima lezione.

Gli embedding sono ovunque:

- sono il **primo layer di ogni LLM**: trasformano gli ID dei token in qualcosa su cui si possono fare conti;
- fanno funzionare la **ricerca per significato**, e quindi i sistemi RAG che costruirai più avanti;
- servono a raggruppare ticket simili, trovare duplicati, consigliare prodotti.

In questa lezione li costruisci da zero, partendo da un testo e senza dire mai al programma che cosa significano le parole. Vedrai:

- da dove si può ricavare il significato, se nessuno te lo spiega;
- come passare dai conteggi ai vettori, con la **PMI** e la SVD;
- come fa la stessa cosa una piccola rete neurale (**word2vec**);
- perché *re − uomo + donna* dà *regina*;
- come si passa dalle parole alle frasi intere, e da lì a un motore di ricerca.

Ti servono i vettori e il coseno (lezione 1), la SVD (lezione 2), i logaritmi e la sigmoid.

## Come funziona

### Un numero per parola non basta

Dalla lezione scorsa ogni token ha un ID. Mettiamo che `cat` sia 5, `dog` 9 e `car` 6. Potremmo dare questi numeri direttamente alla rete? No: sarebbe come dire che *car* è una via di mezzo tra *cat* e *dog*, soltanto perché 6 sta tra 5 e 9.

Una soluzione più onesta è il vettore **one-hot**: tanti zeri quante sono le parole del vocabolario, e un solo 1 nella posizione della parola. Con tre parole:

$$
\text{cat} = [1, 0, 0] \qquad \text{dog} = [0, 1, 0] \qquad \text{car} = [0, 0, 1]
$$

Adesso nessuna parola è "in mezzo". Però il prodotto scalare tra due parole diverse è sempre zero: sono tutte perpendicolari, tutte **ugualmente diverse**. In più i vettori sono enormi, uno zero per ogni parola del vocabolario.

Servono vettori **densi**: corti, con tutti i numeri che dicono qualcosa. Se li scegliessimo a mano, potremmo usare due qualità, "quanto è un animale" e "quanto è un veicolo":

![Vettori one-hot, tutti perpendicolari, e vettori densi, dove cat e dog sono vicini](figures/dense.it.svg)

*A sinistra ogni parola va per conto suo. A destra cat e dog puntano quasi nella stessa direzione.*

Scrivere a mano le qualità di 100.000 parole è impossibile. Bisogna ricavarle dai testi.

### Il significato sta nel contesto

Leggi queste frasi, in cui una parola è inventata:

- *Il **flumo** dorme vicino al fuoco.*
- *Ho dato da mangiare al **flumo**.*
- *Il **flumo** ha graffiato il divano.*

Non hai mai visto un flumo, ma sai già che è un animale domestico, probabilmente un gatto. L'hai capito dalle parole **intorno**. Il linguista John Firth lo diceva così, nel 1957: una parola si riconosce dalla compagnia che frequenta.

È un'osservazione che un computer può usare, perché le compagnie si possono **contare**. Scegliamo una finestra, per esempio quattro parole a sinistra e quattro a destra, e per ogni parola segniamo chi le sta intorno:

![Tre frasi con la parola evidenziata e il suo contesto](figures/window.it.svg)

*cat e dog hanno lo stesso contesto. van ne ha uno diverso.*

Il risultato è una tabella con una riga per ogni parola e una colonna per ogni parola di contesto. Le righe di *cat* e *dog* si assomigliano, quella di *car* no. **Ogni riga è già un embedding**, per quanto grossolano: un vettore che descrive una parola con le sue frequentazioni.

### I conteggi ingannano: la PMI

C'è un problema: la parola che sta più spesso vicino a *cat* è *the*. Ma *the* sta vicino a tutto, quindi non ci dice niente di *cat*. Quello che conta non è quante volte due parole compaiono insieme, ma **quante volte in più rispetto al caso**.

Nella lezione sulla probabilità hai visto che cosa succede quando due eventi sono indipendenti: la probabilità di vederli insieme è il prodotto delle due probabilità. Confrontiamo allora quello che succede davvero con quello che succederebbe per caso:

$$
\text{PMI}(w, c) = \log_2 \frac{P(w, c)}{P(w)\,P(c)}
$$

Simbolo per simbolo: $w$ è la parola, $c$ la parola di contesto, $P(w, c)$ è la frequenza con cui compaiono insieme, $P(w)$ e $P(c)$ le frequenze di ciascuna. PMI sta per *pointwise mutual information*.

Proviamo con i numeri del testo che useremo tra poco. *cat* fa parte dell'1,06% delle coppie, *eats* dell'1,84%. Se non c'entrassero niente l'una con l'altra, le vedremmo insieme nello $0{,}0106 \cdot 0{,}0184 = 0{,}0195\%$ dei casi. Invece succede nello 0,1686%:

$$
\text{PMI}(\text{cat}, \text{eats}) = \log_2 \frac{0{,}1686}{0{,}0195} \approx \log_2 8{,}7 \approx 3{,}1
$$

Quasi nove volte più del caso: tra le due c'è un legame. Per *cat* e *the* il rapporto è 1,09 e la PMI 0,12, cioè quasi niente. Il logaritmo mette le cose in ordine: 0 significa "come per caso", ogni punto in più significa "il doppio".

Se due parole non compaiono mai insieme, il rapporto è 0 e il logaritmo va a $-\infty$. In pratica si tengono solo i valori positivi e si sostituisce il resto con zero. È la **PPMI**, dove la prima P sta per *positive*.

![Tabella della PPMI tra cinque parole e sei contesti](figures/ppmi.it.svg)

*the vale quasi zero per tutti. Le righe di cat e dog sono quasi identiche, e così quelle di car e truck.*

### Da righe lunghissime a vettori corti

Le righe della tabella hanno un numero per ogni parola del vocabolario: con 100.000 parole, 100.000 numeri, quasi tutti zero. E molte colonne dicono la stessa cosa: *eats*, *food*, *sleeps*, *hungry* sono tutti modi di dire "è un animale".

Hai già lo strumento giusto: la **SVD** trova da sola le poche direzioni che riassumono una tabella. Nella lezione di algebra lineare aveva scoperto i generi dei film senza che nessuno glieli dicesse. Qui fa lo stesso con le parole. Si tengono i primi $k$ pezzi:

$$
E = U_k \sqrt{\Sigma_k}
$$

$U_k$ sono le prime $k$ colonne di $U$, $\Sigma_k$ i primi $k$ valori singolari. Ogni riga di $E$ è l'embedding di una parola: $k$ numeri, di solito tra 100 e 1.000 nei casi reali, 10 nel nostro.

I singoli numeri non hanno un nome: non troverai scritto "questa è l'animalità". Quello che conta sono le **distanze**.

### Imparare i vettori invece di contare: word2vec

Contare funziona, ma con miliardi di parole la tabella diventa ingestibile. Nel 2013 un gruppo di Google propose un'altra strada, **word2vec**: partire da vettori casuali e correggerli un po' alla volta, con il gradient descent, leggendo il testo.

Il trucco è inventarsi un gioco. Mostriamo alla rete due parole e le chiediamo: *queste due stavano davvero vicine nel testo, oppure le ho accoppiate a caso?*

- (`cat`, `eats`): coppia vera, la risposta giusta è 1;
- (`cat`, `garage`): coppia inventata, la risposta giusta è 0.

Ogni parola ha due vettori: $\mathbf{a}_w$ quando è la parola centrale, $\mathbf{b}_c$ quando fa da contesto. La previsione è la più semplice che si possa immaginare, un prodotto scalare trasformato in probabilità dalla sigmoid:

$$
P(\text{coppia vera}) = \sigma(\mathbf{a}_w \cdot \mathbf{b}_c)
$$

La loss è la cross-entropy, con una coppia vera e $K$ parole pescate a caso:

$$
\text{loss} = -\ln \sigma(\mathbf{a}_w \cdot \mathbf{b}_c) - \sum_{k=1}^{K} \ln\bigl(1 - \sigma(\mathbf{a}_w \cdot \mathbf{b}_{n_k})\bigr)
$$

Il primo termine **avvicina** i vettori di parole che stanno insieme. Il secondo **allontana** quelli delle coppie inventate. Le parole pescate a caso si chiamano *negative samples*, esempi negativi, e servono davvero: senza di loro la soluzione più comoda sarebbe dare a tutte le parole lo stesso vettore.

Perché *cat* e *dog* finiscono vicini, se non compaiono mai nella stessa frase? Perché devono andare d'accordo con le **stesse** parole di contesto. Tirati nelle stesse direzioni, arrivano nello stesso posto.

Del gioco in sé non importa niente a nessuno. Finito il training si buttano via le previsioni e si tengono i vettori. È uno schema che ritroverai spesso: si inventa un compito facile da correggere, e quello che interessa davvero è ciò che la rete impara per risolverlo.

### Le differenze hanno un significato

Gli embedding hanno una proprietà che all'epoca sorprese tutti. Non sono significative solo le posizioni, ma anche le **direzioni**:

$$
\mathbf{v}_{\text{king}} - \mathbf{v}_{\text{man}} + \mathbf{v}_{\text{woman}} \approx \mathbf{v}_{\text{queen}}
$$

![Un parallelogramma: man, woman, king, queen](figures/analogy.it.svg)

*La freccia da man a king e quella da woman a queen sono quasi uguali. Così anche le altre due.*

Letta a parole: prendi "re", togli quello che ha in comune con "uomo", aggiungi quello che ha in comune con "donna". La spiegazione sta nei contesti: *king* condivide con *queen* i troni e le corone, e con *man* tutto ciò che si dice di un uomo. Sono due ingredienti separati, e le sottrazioni li separano.

Non aspettarti che funzioni sempre: gli esempi famosi sono scelti tra i migliori. Ma l'idea che in questi spazi le direzioni corrispondano a concetti è rimasta, e vale anche dentro gli LLM.

### Dalle parole alle frasi

Per la ricerca non servono vettori di parole, ma di frasi o paragrafi. Il modo più semplice è fare la **media** dei vettori delle parole. Come punto di partenza funziona, ma "il cane morde l'uomo" e "l'uomo morde il cane" danno lo stesso risultato.

I modelli moderni usano un transformer, che vedrai nelle prossime due lezioni, e lo addestrano con lo stesso gioco di word2vec applicato alle frasi. Si raccolgono coppie che vanno d'accordo, per esempio una domanda e la sua risposta. Poi si prende un gruppo di coppie, si calcolano tutte le somiglianze e si chiede al modello di riconoscere quelle giuste:

![Tabella di somiglianze tra tre domande e tre documenti](figures/contrastive.it.svg)

*Per ogni domanda il documento giusto è uno solo. Gli altri del gruppo fanno da esempi negativi, gratis.*

Per la domanda $i$ la loss è una cross-entropy su una riga della tabella:

$$
\text{loss}_i = -\ln \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}
$$

$s_{ij}$ è la cosine similarity tra la domanda $i$ e il documento $j$; $\tau$ (tau) è un numero piccolo, come 0,05, che rende la scelta più netta. È una normalissima softmax, in cui le "classi" sono i documenti del gruppo. Si chiama training **contrastivo**, perché il modello impara per contrasto. La stessa tecnica, applicata a immagini e didascalie, permette di cercare una foto descrivendola.

## Scriviamo il codice

Costruiamo gli embedding nei due modi, contando e imparando, e li usiamo per una piccola ricerca per significato.

### Passo 1: il problema, in numeri

`np.eye(3)` crea la matrice identità: le sue righe sono i tre vettori one-hot. Li confrontiamo con vettori scelti a mano, dove il primo numero dice "animale" e il secondo "veicolo".

```python
import numpy as np

words = ["cat", "dog", "car"]
one_hot = np.eye(3)
print("one-hot   cat·dog", one_hot[0] @ one_hot[1], "  cat·car", one_hot[0] @ one_hot[2])

chosen = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])      # [animal, vehicle], written by hand
unit = chosen / np.linalg.norm(chosen, axis=1, keepdims=True)
print(f"by hand   cat·dog {unit[0] @ unit[1]:.2f}  cat·car {unit[0] @ unit[2]:.2f}")
```
```text
one-hot   cat·dog 0.0   cat·car 0.0
by hand   cat·dog 0.99  cat·car 0.22
```

Con i vettori one-hot un gatto somiglia a un cane quanto a un'automobile: zero in entrambi i casi. Con i vettori densi la differenza è netta. Ora facciamo in modo che questi numeri vengano fuori da soli.

### Passo 2: un testo e i suoi conteggi

Serve un testo in cui i contesti siano chiari. Lo generiamo noi: 4.000 frasi brevi, costruite riempiendo degli schemi con parole prese a caso. Ci sono animali, veicoli, sovrani e persone comuni. *king* e *man* compaiono anche in frasi tipicamente maschili (la barba, il padre), *queen* e *woman* in frasi tipicamente femminili.

Poi contiamo: per ogni parola, chi le sta intorno entro quattro posizioni.

```python
import random
random.seed(0)

groups = {"animal": ["cat", "dog", "horse"], "vehicle": ["car", "truck", "van"],
          "royal": ["king", "queen"], "common": ["man", "woman"],
          "male": ["king", "man"], "female": ["queen", "woman"]}
sentences = {"animal": ["the {} eats fresh food", "the {} sleeps near the fire",
                        "a hungry {} eats meat"],
             "vehicle": ["the {} needs fuel now", "the {} stops at the garage",
                         "a noisy {} burns fuel"],
             "royal": ["the {} wears a golden crown", "the {} sits on the throne"],
             "common": ["the {} works in an office", "the {} waits for the bus"],
             "male": ["the {} shaves his beard", "the {} is a father"],
             "female": ["the {} combs her long hair", "the {} is a mother"]}

corpus = []
for _ in range(4000):
    kind = random.choice(list(groups))
    corpus.append(random.choice(sentences[kind]).format(random.choice(groups[kind])).split())

vocab = sorted({w for s in corpus for w in s})
index = {w: i for i, w in enumerate(vocab)}
counts = np.zeros((len(vocab), len(vocab)))
for s in corpus:
    for i, w in enumerate(s):
        for j in range(max(0, i - 4), min(len(s), i + 5)):     # four words on each side
            if i != j: counts[index[w], index[s[j]]] += 1

for w in ("cat", "dog", "car"):
    print(w, {c: int(counts[index[w], index[c]]) for c in ("the", "eats", "fire", "fuel")})
```
```text
cat {'the': 228, 'eats': 163, 'fire': 74, 'fuel': 0}
dog {'the': 247, 'eats': 145, 'fire': 80, 'fuel': 0}
car {'the': 224, 'eats': 0, 'fire': 0, 'fuel': 153}
```

Le righe di *cat* e *dog* hanno la stessa forma, quella di *car* è diversa. Il programma non sa che cosa sia un gatto, ma i numeri lo raccontano già. Nota anche *the*, in testa per tutti senza dire niente di nessuno.

### Passo 3: dal conteggio alla PMI

`np.outer(alone, alone)` costruisce la tabella dei prodotti $P(w) P(c)$, cioè quello che ci aspetteremmo dal puro caso. La dividiamo per quella vera e prendiamo il logaritmo.

```python
total = counts.sum()
together = counts / total                                      # how often they are seen together
alone = together.sum(axis=1)                                   # how often each word appears
with np.errstate(divide="ignore"):
    pmi = np.log2(together / np.outer(alone, alone))           # against what chance would give
ppmi = np.maximum(pmi, 0)

for c in ("the", "eats", "fire", "fuel"):
    print(f"cat and {c:5s} PMI {pmi[index['cat'], index[c]]:5.2f}")
```
```text
cat and the   PMI  0.12
cat and eats  PMI  3.12
cat and fire  PMI  2.88
cat and fuel  PMI  -inf
```

*the*, che nei conteggi era la prima, ora vale quasi zero. *eats* e *fire* saltano all'occhio. Con *fuel* il risultato è $-\infty$: le due parole non si sono mai incontrate, e `np.maximum(pmi, 0)` lo riporta a zero.

`np.errstate(divide="ignore")` serve soltanto a non far comparire l'avviso sul logaritmo di zero, che qui è previsto.

### Passo 4: dieci numeri per parola

La tabella ha 51 righe e 51 colonne. Con la SVD la riassumiamo in 10 numeri per parola, poi portiamo ogni vettore a lunghezza 1, così il prodotto scalare coincide con il coseno. `nearest` cerca le parole più vicine a un vettore.

```python
U, S, _ = np.linalg.svd(ppmi)
E = U[:, :10] * np.sqrt(S[:10])                                # ten numbers for each word
E /= np.linalg.norm(E, axis=1, keepdims=True)                  # length 1: dot product = cosine

def nearest(vector, skip=(), k=3):
    similarity = E @ (vector / np.linalg.norm(vector))
    best = [vocab[i] for i in np.argsort(-similarity) if vocab[i] not in skip][:k]
    return [(w, round(float(similarity[index[w]]), 2)) for w in best]

for w in ("cat", "truck", "king"):
    print(w, "->", nearest(E[index[w]], skip=[w]))
```
```text
cat -> [('dog', 1.0), ('horse', 1.0), ('eats', 0.6)]
truck -> [('car', 1.0), ('van', 1.0), ('fuel', 0.57)]
king -> [('father', 0.89), ('is', 0.82), ('throne', 0.81)]
```

Vicino a *cat* ci sono *dog* e *horse*, con somiglianza 1; vicino a *truck* gli altri veicoli. In un testo artificiale come questo gli animali compaiono in frasi identiche, quindi i vettori sono praticamente gli stessi. In un testo vero le somiglianze sarebbero più sfumate, con *cat* più vicino a *dog* che a *horse*.

*king* invece è circondato da parole di argomento simile: *father*, *throne*. È normale: un embedding costruito così mette vicino sia quello che si **assomiglia** sia quello che **sta spesso insieme**.

![I dieci nomi disposti su un piano](figures/space.it.svg)

*I vettori hanno dieci numeri. Qui li vedi proiettati sulle due direzioni in cui i dieci nomi variano di più: tre gruppi ben separati.*

### Passo 5: fare i conti con le parole

Proviamo l'analogia. Dai risultati togliamo le tre parole di partenza, che sarebbero ovviamente vicinissime.

```python
v = {w: E[index[w]] for w in vocab}
question = v["king"] - v["man"] + v["woman"]
print("king - man + woman ->", nearest(question, skip=["king", "man", "woman"], k=2))
```
```text
king - man + woman -> [('queen', 1.0), ('mother', 0.88)]
```

*queen*, al primo posto. Il programma ha letto 4.000 frasi e non ha mai visto scritto che la regina è la versione femminile del re: l'ha ricavato da troni, barbe e capelli lunghi. Al secondo posto c'è *mother*, che ha senso anche lei.

### Passo 6: imparare invece di contare

Ora la strada di word2vec. Mettiamo in fila tutte le coppie parola-contesto, poi a ogni step ne peschiamo 128 vere e affianchiamo a ciascuna cinque parole a caso. Per ogni parola partiamo da 10 numeri casuali.

Il gradiente è lo stesso della lezione sulla cross-entropy: con sigmoid e cross-entropy l'errore è semplicemente *previsione meno risposta giusta*. Moltiplicato per l'altro vettore della coppia, dice come spostare il primo.

```python
rng = np.random.default_rng(0)
pairs = np.array([(index[w], index[s[j]]) for s in corpus for i, w in enumerate(s)
                  for j in range(max(0, i - 4), min(len(s), i + 5)) if i != j])
A = rng.normal(0, 0.1, (len(vocab), 10))                       # one vector per word
B = rng.normal(0, 0.1, (len(vocab), 10))                       # one per word, when it is context
sigmoid = lambda x: 1 / (1 + np.exp(-x))

losses = []
for step in range(6000):
    w, c = pairs[rng.integers(0, len(pairs), 128)].T
    fake = rng.integers(0, len(vocab), (128, 5))               # five random words for each real one
    context = np.column_stack([c, fake])
    target = np.zeros((128, 6)); target[:, 0] = 1              # 1 = really seen together
    p = sigmoid(np.einsum("nd,nkd->nk", A[w], B[context]))
    error = p - target
    step_a = np.einsum("nk,nkd->nd", error, B[context])
    step_b = error[:, :, None] * A[w][:, None]
    np.add.at(A, w, -0.05 * step_a)
    np.add.at(B, context, -0.05 * step_b)
    losses.append(-np.log(np.where(target == 1, p, 1 - p) + 1e-9).sum(axis=1).mean())

for start in (0, 1000, 5000):
    print(f"steps {start}-{start + 500}: mean loss {np.mean(losses[start:start + 500]):.2f}")

learned = A / np.linalg.norm(A, axis=1, keepdims=True)
for w in ("cat", "truck"):
    order = np.argsort(-(learned @ learned[index[w]]))
    print(w, "->", [vocab[i] for i in order if vocab[i] != w][:2])
```
```text
steps 0-500: mean loss 1.90
steps 1000-1500: mean loss 1.76
steps 5000-5500: mean loss 1.75
cat -> ['dog', 'horse']
truck -> ['van', 'car']
```

Due righe meritano una spiegazione.

- `np.einsum("nd,nkd->nk", ...)` calcola tanti prodotti scalari in un colpo solo: per ognuna delle 128 parole (`n`), con ognuno dei 6 contesti (`k`), somma sulle 10 dimensioni (`d`).
- `np.add.at(A, w, ...)` serve perché nello stesso gruppo una parola può comparire più volte. Con un normale `A[w] -= ...` NumPy terrebbe solo l'ultima correzione, mentre `add.at` le somma tutte.

La loss scende di poco, e non deve preoccuparti: molte coppie inventate sono per caso coppie vere, quindi il gioco non si può vincere sempre. Quello che ci interessa sono i vettori, e quelli sono giusti: *cat* con *dog* e *horse*, *truck* con *van* e *car*. **Due metodi diversissimi, contare e imparare, arrivano alla stessa mappa.** Nel 2014 due ricercatori hanno dimostrato che non è un caso: word2vec, sotto sotto, sta scomponendo proprio una tabella di PMI.

### Passo 7: cercare per significato

Per finire, un motore di ricerca in miniatura. Il vettore di una frase è la media dei vettori delle sue parole, in cui le parole rare pesano di più: *the* compare quasi ovunque e non aiuta a distinguere niente. Il peso è il logaritmo di quanto una parola è rara.

```python
documents = ["the horse sleeps near the fire", "the truck stops at the garage",
             "the queen sits on the throne", "a hungry dog eats meat"]
rarity = {w: np.log(len(corpus) / sum(w in s for s in corpus)) for w in vocab}

def embed(text):
    known = [w for w in text.split() if w in index]
    v = sum(rarity[w] * E[index[w]] for w in known)            # rare words weigh more
    return v / np.linalg.norm(v)

library = np.array([embed(d) for d in documents])
for query in ("noisy van burns fuel", "golden crown"):
    scores = library @ embed(query)
    shared = [len(set(query.split()) & set(d.split())) for d in documents]
    print(f"{query!r}: best is {documents[scores.argmax()]!r} ({scores.max():.2f})")
    print("   words in common with each document:", shared)
```
```text
'noisy van burns fuel': best is 'the truck stops at the garage' (0.44)
   words in common with each document: [0, 0, 0, 0]
'golden crown': best is 'the queen sits on the throne' (0.82)
   words in common with each document: [0, 0, 0, 0]
```

Guarda la seconda riga di ogni risultato: **zero parole in comune con tutti i documenti**. Una ricerca per parole chiave non avrebbe trovato niente. Eppure "noisy van burns fuel" arriva alla frase sul camion in garage, e "golden crown" alla regina sul trono. È il problema della password da cui siamo partiti, risolto con una media e un prodotto scalare.

Guarda anche i punteggi: 0,44 in un caso e 0,82 nell'altro, e tutti e due sono la risposta migliore. Il numero da solo non dice quasi niente; conta l'ordine.

Per eseguirlo: `python learn.py run 30`.

## In produzione

### Usare un modello già pronto

Per un prodotto non si addestrano embedding da zero: si prende un modello già pronto. Con la libreria `sentence-transformers`:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-small")
docs = model.encode(["passage: Reimpostare le credenziali di accesso",
                     "passage: Tracciare una spedizione"], normalize_embeddings=True)
query = model.encode(["query: come cambio la password"], normalize_embeddings=True)
print(query @ docs.T)
```

Nota i prefissi `query:` e `passage:`. Questo modello è stato addestrato così, distinguendo le domande dai documenti: senza prefissi funziona peggio e non ti avvisa. Leggi sempre la pagina del modello.

### Come scegliere il modello

| Che cosa controllare | Perché |
|---|---|
| **Lingue** | un modello solo inglese, sull'italiano, dà risultati mediocri senza dirtelo |
| **Lunghezza massima** | il testo oltre il limite (spesso 512 token) viene ignorato in silenzio |
| **Dimensione dei vettori** | 1.024 numeri per 10 milioni di documenti sono circa 40 GB in float32 |
| **Prefissi e istruzioni** | cambiano da modello a modello e incidono sui risultati |
| **Risultati sui tuoi dati** | le classifiche pubbliche usano testi diversi dai tuoi |

L'ultima riga è la più importante. Prepara 50 coppie *domanda, documento giusto* dai tuoi dati e misura quante volte il documento giusto è tra i primi cinque risultati. Un pomeriggio di lavoro che vale più di qualsiasi classifica.

### Cercare tra milioni di vettori

Confrontare la domanda con ogni documento va benissimo fino a qualche centinaio di migliaia di vettori: è un solo prodotto tra matrici. Oltre si usano indici **approssimati**, come HNSW, che collegano i vettori in una rete di vicini e ne visitano solo una piccola parte. Sono velocissimi, ma ogni tanto si lasciano sfuggire un risultato. I database vettoriali (pgvector, Qdrant e simili) fanno questo mestiere.

### Gli embedding dentro un LLM

In un LLM la tabella degli embedding è semplicemente il primo layer: una matrice con una riga per token. Il token con ID 391 prende la riga 391. All'inizio i numeri sono casuali, e il training li corregge insieme a tutti gli altri pesi. In PyTorch si scrive `nn.Embedding(vocabolario, dimensione)`, e tra due lezioni lo userai nel tuo GPT.

C'è però una differenza importante. Qui ogni parola ha **un vettore solo**. Ma *bank*, in inglese, è sia la banca sia la riva del fiume. Un vettore fisso può solo fare una media tra i due significati. Per risolvere questo problema serve l'attention, che è la prossima lezione.

## Errori tipici

**Aspettarsi che capisca i contrari.** "Mi piace questo prodotto" e "non mi piace questo prodotto" sono vicinissimi: stesso argomento, quasi stesse parole. Per distinguere un sì da un no usa un classificatore o un LLM, non la distanza.

**Testo troncato in silenzio.** Dai al modello un documento di dieci pagine e lui ne legge una. Nessun errore, nessun avviso: semplicemente nove pagine non si trovano mai. I documenti vanno divisi in parti, e ci dedichiamo una lezione intera.

**Copiare una soglia da un tutorial.** "Se la somiglianza supera 0,8 è rilevante" vale, forse, per il modello di chi l'ha scritto. Alcuni modelli danno 0,7 anche a testi che non c'entrano nulla. Scegli la soglia sui tuoi dati.

**Cercare codici e nomi propri.** "Errore E-4071" ed "Errore E-4072" per un embedding sono la stessa cosa. In questi casi vince la vecchia ricerca per parole chiave; infatti i sistemi migliori le usano insieme.

**Mescolare vettori di modelli diversi.** Hanno magari la stessa lunghezza, quindi il codice gira e dà risultati. Senza senso. Salva accanto a ogni vettore il nome e la versione del modello che l'ha creato.

**Dimenticare che gli embedding ereditano i pregiudizi.** Se nei testi "infermiera" sta sempre vicino a "lei" e "ingegnere" a "lui", lo stesso legame finisce nei vettori. Tienine conto se li usi per decisioni che riguardano persone.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| **Embedding** | un vettore che rappresenta una parola, una frase o un'immagine, in cui la vicinanza indica somiglianza di significato |
| **One-hot** | un vettore di zeri con un solo 1, nella posizione della parola |
| **Vettore denso** | un vettore corto, in cui tutti i numeri portano informazione |
| **Contesto** | le parole che stanno intorno a quella che ci interessa |
| **Co-occorrenza** | il fatto che due parole compaiano vicine; si può contare |
| **PMI / PPMI** | quanto due parole stanno insieme più che per caso / la stessa cosa, senza i valori negativi |
| **word2vec** | un metodo che impara gli embedding distinguendo le coppie vere da quelle inventate |
| **Negative sample** | una coppia inventata, usata come esempio di ciò che non va insieme |
| **Training contrastivo** | un training che avvicina le coppie giuste e allontana le altre |
| **Cosine similarity** | il coseno dell'angolo tra due vettori: 1 se puntano nella stessa direzione |
| **Ricerca semantica** | la ricerca basata sul significato invece che sulle parole esatte |
| **Indice approssimato** | una struttura che trova i vettori più vicini senza controllarli tutti |

## Esercizio: Una ricerca senza risultati ripetuti

Cerchi "come chiedo un rimborso" e ricevi cinque versioni quasi identiche dello stesso articolo. Sono tutte pertinenti, ma le ultime quattro non ti aggiungono niente.

Scrivi prima la ricerca normale, quella della lezione, facendo attenzione ai vettori tutti a zero. Poi la **maximal marginal relevance** (MMR), che sceglie i risultati uno alla volta e a ogni scelta dà un voto a ogni documento:

$$
\text{voto} = \lambda \cdot \text{somiglianza con la domanda} - (1 - \lambda) \cdot \text{somiglianza con il più simile già scelto}
$$

$\lambda$ (nel codice `trade_off`) va da 0 a 1. Con 1 conta soltanto la pertinenza, e si torna alla ricerca normale. Più scende, più vengono premiati i risultati diversi dai precedenti.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 30
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

**1. Una PMI a mano.** In un testo ci sono 1.000 coppie di parole. *caffè* è in 50, *tazza* in 40, insieme compaiono in 16. Calcola la PMI.
*Suggerimento:* quante volte le vedresti insieme per puro caso? Dividi 16 per quel numero, poi prendi il logaritmo in base 2.

**2. Quanto è grande la finestra?** Ripeti i Passi 2-4 con una finestra di una sola parola per lato, poi di quattro. Come cambiano i vicini di *king*?
*Suggerimento:* con una finestra stretta contano i vicini immediati, e sono premiate le parole **intercambiabili**. Con una larga conta l'argomento.

**3. Una parola con due significati.** Aggiungi al testo la parola `bat` sia in frasi da animale sia in frasi di sport, che scriverai tu. Dove finisce il suo vettore?
*Suggerimento:* confrontalo sia con *cat* sia con le parole dello sport. Tieni a mente il risultato per la prossima lezione.

**4. Una ricerca vera.** Raccogli 100 domande frequenti da un sito che conosci e costruisci una ricerca con un modello di `sentence-transformers`. Scrivi 30 domande con parole diverse da quelle del sito e, per ognuna, la risposta attesa.
*Suggerimento:* aggiungi un confronto con una ricerca che conta le parole in comune. Se non la batti, qualcosa non va.

**Hai finito quando** sai dire in quante delle 30 domande la risposta giusta è tra le prime tre, con gli embedding e con le parole chiave, e hai guardato una per una quelle sbagliate.

## Mettiti alla prova

**1. Perché non basta dare a ogni parola un vettore one-hot?**

- **A.** Perché occupa poco spazio
- **B.** Perché tutte le parole risultano ugualmente diverse tra loro
- **C.** Perché non si può moltiplicare

<details>
<summary>Risposta</summary>

**B.** Il prodotto scalare tra due vettori one-hot diversi è sempre zero: gatto è lontano da cane quanto da camion.

</details>

**2. Da dove prende il significato un embedding?**

- **A.** Dalle parole che compaiono negli stessi contesti
- **B.** Da un dizionario scritto a mano
- **C.** Dalla lunghezza della parola

<details>
<summary>Risposta</summary>

**A.** Parole usate negli stessi contesti ricevono vettori simili. Nessuno scrive da nessuna parte che cosa significano.

</details>

**3. La PMI tra due parole è 3. Che cosa vuol dire?**

- **A.** Che compaiono insieme 3 volte
- **B.** Che compaiono insieme 8 volte più spesso di quanto farebbero per caso
- **C.** Che distano 3 parole

<details>
<summary>Risposta</summary>

**B.** La PMI è un logaritmo in base 2: 3 significa 2 alla terza, cioè 8 volte il valore atteso per puro caso.

</details>

**4. Hai cambiato modello di embedding. Che cosa fai con i vettori già salvati?**

- **A.** Li tieni: i vettori sono universali
- **B.** Li ricalcoli tutti con il modello nuovo
- **C.** Li normalizzi e vanno bene

<details>
<summary>Risposta</summary>

**B.** Ogni modello costruisce uno spazio tutto suo. Confrontare vettori di modelli diversi è come usare le coordinate di una mappa su un'altra.

</details>

**5. "Aumentare il prezzo" e "ridurre il prezzo" risultano molto vicini. Perché?**

- **A.** Perché compaiono in contesti quasi identici
- **B.** Per un errore nel codice
- **C.** Perché hanno lo stesso numero di lettere

<details>
<summary>Risposta</summary>

**A.** Un embedding coglie bene l'argomento di una frase, molto meno se dice una cosa o il suo contrario.

</details>

## Per approfondire

- [Efficient Estimation of Word Representations in Vector Space (word2vec)](https://arxiv.org/abs/1301.3781)
- [Jay Alammar: The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/)
- [Sentence Transformers documentation](https://www.sbert.net/)

---

[← 29. Reti convoluzionali e ricorrenti: immagini, segnali, sequenze](../29-cnn-rnn/README.it.md) &nbsp;·&nbsp; [31. Attention: come le parole si influenzano a vicenda →](../31-attention/README.it.md)
