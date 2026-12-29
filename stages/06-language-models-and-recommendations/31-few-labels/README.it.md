[ML Engineer from scratch](../../../README.it.md) / [Modelli di linguaggio e raccomandazioni](../README.it.md)

# Imparare con pochi dati etichettati

1.297 immagini in archivio e il tempo di etichettarne 40. Il training normale si ferma al 75%. Con self-training, grafi, self-supervised learning e active learning, le stesse 40 etichette arrivano al 97,6%: quasi come averle tutte.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/31-few-labels/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/few-labels)

## A cosa serve

Un piccolo museo ha digitalizzato i suoi registri. Migliaia di pagine scritte a mano, piene di numeri di inventario. Vuole un programma che li legga. Le immagini ci sono già tutte. Mancano le etichette: qualcuno dovrebbe guardarle una per una e scrivere "questo è un 7".

Hai a disposizione una persona per un pomeriggio, e ne etichetterà **40**.

È la situazione più comune che esista. I dati si accumulano da soli, le etichette costano. E a volte costano molto: per una radiografia serve un medico, per un contratto un avvocato, per un guasto bisogna aspettare che succeda.

![Quanto aiutano altre etichette, e che cosa si può fare senza](figures/curve.it.svg)

*Con dieci estrazioni diverse per ogni quantità di etichette.*

La linea blu è il training normale. Con 40 etichette il modello legge bene tre cifre su quattro, per arrivare al 98% ne servono più di mille. Il punto verde invece usa **le stesse 40 etichette**, e ci arrivi alla fine di questa lezione. La differenza sta tutta nelle altre 1.257 immagini, quelle che nessuno ha guardato.

Costruirai cinque strumenti:

- il **self-training**, in cui il modello si etichetta i dati da solo, con i suoi rischi;
- le **etichette che scorrono su un grafo**, da un'immagine alle sue vicine;
- il **self-supervised learning**, per imparare a guardare prima di sapere che cosa si guarda;
- l'**active learning**, cioè scegliere bene quali 40 etichettare;
- la **weak supervision**, quando al posto delle etichette hai delle regole approssimative.

Ti servono la regressione logistica, il clustering, gli embedding e il training loop in PyTorch. Nella lezione sul fine-tuning hai già visto l'idea di fondo applicata ai testi: qui la guardi da vicino, e scopri che ha dei parenti.

## Come funziona

### Perché le immagini senza etichetta servono

Sembra magia: come può insegnare qualcosa un'immagine di cui non sai la risposta? Guarda questi punti.

![Da due etichette a tutte, passando da un vicino all'altro](figures/graph.it.svg)

*A sinistra due soli punti hanno un'etichetta. A destra l'etichetta è passata di vicino in vicino.*

Con i due punti colorati da soli, tracceresti una linea dritta nel mezzo, e sbaglieresti. Sono quelli grigi a mostrarti che i dati formano **due curve**. Non dicono come si chiamano i gruppi, dicono **che forma hanno**.

Tutto quello che segue si regge su un'ipotesi: **cose simili hanno la stessa risposta**. Quando è vera, i dati senza etichetta aiutano moltissimo. Quando è falsa, fanno danni.

### Self-training: il modello si fa i compiti da solo

La prima idea è quasi banale:

1. addestri il modello sulle 40 etichette;
2. gli fai leggere le altre immagini;
3. dove è molto sicuro, prendi la sua risposta per buona;
4. riaddestri su tutto, e ricominci.

La risposta che il modello si è dato da solo si chiama **pseudo-label**:

$$
\tilde{y} = \arg\max_c\, p(c \mid x) \qquad \text{se} \quad \max_c\, p(c \mid x) > \tau
$$

- $p(c \mid x)$ è la probabilità che il modello assegna alla cifra $c$ per l'immagine $x$;
- $\arg\max$ è la cifra con la probabilità più alta;
- $\tau$ (tau) è la soglia di sicurezza, per esempio 0,8.

Il rischio è evidente: se il modello è sicuro di una cosa sbagliata, ora la **studia** come se fosse vera, e se ne convince ancora di più. E c'è un secondo rischio, più nascosto, che vedrai al passo 2.

### Etichette che scorrono su un grafo

La seconda idea prende il disegno di prima alla lettera. Si costruisce un **grafo**: ogni immagine è un nodo, collegato alle 7 immagini che le somigliano di più. Poi le etichette note scorrono lungo i collegamenti, come inchiostro sulla carta assorbente:

$$
F \leftarrow \alpha\, S F + (1 - \alpha)\, Y
$$

- $Y$ è una tabella con una riga per immagine e una colonna per cifra: contiene un 1 dove l'etichetta è nota, zero altrove;
- $F$ ha la stessa forma, e contiene quanto "inchiostro" di ogni cifra è arrivato a ogni immagine;
- $S$ dice chi è vicino di chi, quindi $S F$ vuol dire "prendi l'inchiostro dai tuoi vicini";
- $\alpha$, per esempio 0,95, è la parte presa dai vicini. Il resto tiene ferme le etichette di partenza.

Si ripete qualche decina di volte. Alla fine ogni immagine prende la cifra di cui ha ricevuto più inchiostro. Non c'è nessun modello addestrato: contano solo le somiglianze.

### Self-supervised: riconoscere la propria gemella

I metodi visti finora confrontano pixel con pixel. Ma due 7 scritti da persone diverse, uno più inclinato dell'altro, hanno pixel molto diversi. Servirebbe una rappresentazione che ignori l'inclinazione e badi alla forma.

La si può ottenere **senza etichette**, con un gioco. Prendi un'immagine e fanne due varianti: una un po' ruotata, l'altra spostata, tutte e due sporcate di rumore. Sono **gemelle**. Mescolale con quelle di altre immagini e chiedi alla rete: "qual è la tua gemella?"

![Il training senza etichette: riconoscere la propria gemella](figures/twins.it.svg)

*Le varianti sono generate dal codice del passo 4.*

La risposta giusta la conosciamo, perché le varianti le abbiamo fatte noi. Per vincere, la rete deve imparare che cosa resta uguale quando una cifra viene ruotata o spostata: la sua forma. Si chiama **contrastive learning**, e la loss è una cross-entropy che conosci già:

$$
\text{loss}_i = -\ln \frac{e^{\,\text{sim}(z_i,\, z_j) / T}}{\sum_{k \neq i} e^{\,\text{sim}(z_i,\, z_k) / T}}
$$

- $z_i$ è il vettore che la rete produce per la variante $i$, e $z_j$ quello della sua gemella;
- $\text{sim}$ è il coseno, cioè quanto puntano nella stessa direzione;
- al denominatore ci sono tutte le altre varianti del gruppo;
- $T$ è la **temperatura**: più è bassa, più conta battere le rivali più somiglianti.

Facciamo il conto con una gemella a 0,9 e due estranee a 0,1 e 0,2, con $T = 0{,}2$. Gli esponenziali sono $e^{4{,}5} = 90$, $e^{0{,}5} = 1{,}6$ ed $e^{1} = 2{,}7$. La gemella prende $90 / 94{,}3 = 95\%$, e la loss è appena 0,05. Se anche le estranee fossero a 0,9, prenderebbe il 33% e la loss salirebbe a 1,1.

È lo stesso spirito delle parole coperte nella lezione sul fine-tuning: un compito di cui non importa a nessuno, che per essere risolto obbliga a capire. Dopo, ai vettori si aggiunge un classificatore semplice, e per quello 40 etichette valgono molto di più.

### Active learning: scegliere che cosa chiedere

Finora le 40 immagini erano estratte a caso. Ma se puoi scegliere tu quali far vedere alla persona, quali scegli?

![Tre modi di scegliere quali immagini far etichettare](figures/choose.it.svg)

*Il colore indica il gruppo, i cerchi bianchi le immagini scelte.*

- **Tipiche.** Raggruppi le immagini con k-means e prendi quella al centro di ogni gruppo. Così copri tutti i casi, senza doppioni.
- **Incerte.** Chiedi al modello dove esita. Si misura con il **margine**, la distanza tra le due risposte più probabili: 0,45 contro 0,44 vuol dire "non ne ho idea".

Sembrerebbe ovvio che le incerte siano meglio, perché insegnano di più. Tra poco vedrai che dipende da **quando** lo chiedi.

### Weak supervision: regole invece di etichette

A volte non hai nemmeno 40 etichette, ma qualcuno che conosce il mestiere: "se c'è scritto *fuoco* è urgente", "se scrive tutto maiuscolo di solito è urgente". Sono regole imperfette, che spesso tacciono e a volte si contraddicono.

![Cinque regole imperfette votano, e le più affidabili contano di più](figures/rules.it.svg)

*Sì vuol dire urgente, il trattino vuol dire che la regola tace. Nell'ultima riga le regole che dicono sì sono in maggioranza, ma perdono.*

La **weak supervision** le fa votare tutte, ma non alla pari. Il peso giusto per una regola che ha ragione con probabilità $a$ è lo stesso logaritmo che hai incontrato con naive Bayes:

$$
\text{peso} = \ln \frac{a}{1 - a}
$$

Una regola giusta nel 95% dei casi pesa $\ln 19 = 2{,}9$. Una giusta nel 60% pesa $\ln 1{,}5 = 0{,}4$. La prima vale quanto **sette** della seconda.

Resta un problema: come fai a sapere quanto è affidabile una regola, se non hai le risposte? Guardando **quanto va d'accordo con le altre**. Chi concorda spesso con la maggioranza probabilmente ha ragione; ricalcoli i pesi, rifai la votazione, e ripeti finché i numeri non si fermano.

## Scriviamo il codice

### Passo 1: quanto valgono 40 etichette

Usiamo un dataset vero, contenuto in scikit-learn: 1.797 cifre scritte a mano, di 8×8 pixel. Ne mettiamo da parte 500 per il voto. Delle altre 1.297 conosciamo la risposta, ma facciamo finta di no: la guarderemo solo per le immagini "etichettate dalla persona".

Il risultato dipende molto da **quali** 40 immagini capitano, quindi ripetiamo ogni prova con 10 estrazioni diverse.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

images, digit = load_digits(return_X_y=True)               # 1,797 handwritten digits, 8x8 pixels
rng = np.random.default_rng(0)
order = rng.permutation(len(images))
X, y = images[order[:1297]] / 16, digit[order[:1297]]      # the archive: y is hidden from us...
X_test, y_test = images[order[1297:]] / 16, digit[order[1297:]]          # ...and 500 for the mark

def draw(n, seed):                                         # n images to label, chosen at random
    r = np.random.default_rng(seed)
    while True:
        chosen = r.choice(len(X), n, replace=False)
        if len(set(y[chosen])) == 10: return chosen        # at least one of each digit

def fit(A, labels): return LogisticRegression(max_iter=2000, C=1.0).fit(A, labels)
def average(result, n=40, times=10):                       # the same trial with different draws
    return np.mean([result(draw(n, seed)) for seed in range(times)])

for n in (20, 40, 80, 200, 1297):
    marks = [fit(X[c], y[c]).score(X_test, y_test) for c in (draw(n, s) for s in range(10))]
    print(f"{n:5d} labels: {np.mean(marks):.1%}   from {min(marks):.0%} to {max(marks):.0%}")
```
```text
   20 labels: 60.2%   from 49% to 65%
   40 labels: 74.7%   from 68% to 82%
   80 labels: 87.5%   from 83% to 90%
  200 labels: 93.1%   from 90% to 94%
 1297 labels: 97.8%   from 98% to 98%
```

Con 40 etichette si ottiene in media il 74,7%, e basta un'estrazione fortunata o sfortunata per oscillare tra il 68 e l'82. Tieni a mente questa forbice quando qualcuno ti mostra **un solo** risultato con pochi dati.

### Passo 2: self-training, due volte

`self_training` è il ciclo in quattro mosse. Cambia solo come si scelgono le immagini da aggiungere: tutte quelle sopra la soglia, oppure le più sicure **per ogni cifra**, 10 al primo giro, 20 al secondo e così via.

```python
def self_training(labelled, answers, choose, rounds=10):
    """The model labels some images by itself, then studies them together with the human labels"""
    model = fit(X[labelled], answers)
    for r in range(1, rounds + 1):
        p = model.predict_proba(X)
        guess, sure = p.argmax(1), p.max(1)
        sure[labelled] = 0                                 # these already have a human answer
        new = choose(guess, sure, r)
        model = fit(np.r_[X[labelled], X[new]], np.r_[answers, guess[new]])
    return model, np.bincount(guess[new], minlength=10)

def above_threshold(guess, sure, r): return np.flatnonzero(sure > 0.8)
def surest_of_each_digit(guess, sure, r):                  # 10 for each digit, then 20, then 30...
    mine = [np.flatnonzero((guess == digit) & (sure > 0)) for digit in range(10)]
    return np.concatenate([i[np.argsort(-sure[i])][:10 * r] for i in mine])

print(f"no self-training       {average(lambda c: fit(X[c], y[c]).score(X_test, y_test)):.1%}")
for choose in (above_threshold, surest_of_each_digit):
    mark = average(lambda c: self_training(c, y[c], choose)[0].score(X_test, y_test))
    added = self_training(draw(40, 0), y[draw(40, 0)], choose)[1]
    print(f"{choose.__name__:22s} {mark:.1%}   added per digit, first draw: {added}")
```
```text
no self-training       74.7%
above_threshold        46.3%   added per digit, first draw: [214 208   0   0  98   0   0 164   0   0]
surest_of_each_digit   88.1%   added per digit, first draw: [100 100 100 100 100 100 100 100 100 100]
```

La versione che trovi in quasi tutte le spiegazioni, quella con la soglia, **peggiora di quasi 30 punti**. Il motivo è nell'ultima colonna:

![Immagini aggiunte per ogni cifra: senza un limite, chi parte avanti prende tutto](figures/rich.it.svg)

*Una delle dieci estrazioni. In ordinata il numero di pseudo-label accettate.*

All'inizio il modello è un po' più sicuro sugli 0 e sugli 1. Ne aggiunge molti, quindi al giro dopo ne è ancora più sicuro, e chiama 0 e 1 anche altre cifre. In pochi giri sei cifre su dieci sono sparite. È un circolo vizioso, lo stesso feedback loop che si incontra nei sistemi di raccomandazione.

Con un numero fisso per ogni cifra il circolo si spezza, e si sale all'88,1%. L'algoritmo è identico, cambia una regola di buon senso.

### Passo 3: il grafo

Nel grafo entrano anche le 500 immagini di test, **senza** la loro risposta: qui non c'è un modello da applicare dopo, le immagini da leggere devono essere già sulla carta. Si chiama apprendimento *trasduttivo*. Va benissimo per un archivio che è già tutto lì, come quello del museo, meno per un servizio che riceve immagini nuove ogni minuto.

```python
def neighbour_graph(A, k=7):
    """S[i, j] > 0 if one of the two images is among the k nearest to the other"""
    sq = (A ** 2).sum(1)
    d = sq[:, None] + sq - 2 * A @ A.T                     # squared distances, without a loop
    np.fill_diagonal(d, np.inf)
    W = np.zeros_like(d)
    np.put_along_axis(W, np.argsort(d, 1)[:, :k], 1.0, axis=1)
    W = np.maximum(W, W.T)
    root = np.sqrt(W.sum(1))
    return (W / root[:, None] / root).astype("float32")    # whoever has many friends weighs less

def spread(S, labelled, answers, alpha=0.95, steps=50):
    """The known labels flow along the graph, from neighbour to neighbour"""
    Y = np.zeros((len(S), 10), "float32")
    Y[labelled, answers] = 1
    F = Y.copy()
    for _ in range(steps):
        F = alpha * S @ F + (1 - alpha) * Y
    return F.argmax(1)

graph = neighbour_graph(np.r_[X, X_test])                  # the test images are in, without answers
mark = average(lambda c: (spread(graph, c, y[c])[len(X):] == y_test).mean())
print(f"labels spread on the graph: {mark:.1%}")
```
```text
labels spread on the graph: 90.8%
```

90,8% senza addestrare niente. Le cifre sono un caso favorevole: due immagini vicine rappresentano quasi sempre la stessa cifra.

### Passo 4: imparare a guardare, senza etichette

`variant` crea una variante: ruota fino a circa 17 gradi, ridimensiona, sposta e aggiunge rumore. La rete usa layer **convoluzionali** (`Conv2d`): invece di guardare tutti i pixel insieme, fanno scorrere piccoli filtri 3×3 sull'immagine, così riconoscono un trattino ovunque si trovi. `MaxPool2d` dimezza la risoluzione, tenendo il valore più forte di ogni quadratino.

Nel ciclo, `twice` contiene le due varianti di ogni immagine, una metà dopo l'altra. La gemella della numero 3 si trova quindi alla posizione `3 + len(batch)`: è quello che calcola `roll`. In tutto il training **non compare mai** `y`.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

def picture(A): return torch.tensor(A, dtype=torch.float32).view(-1, 1, 8, 8)
def variant(x):                                            # a slightly crooked, noisy photocopy
    n = len(x)
    turn, size = (torch.rand(n) - 0.5) * 0.6, 1 + (torch.rand(n) - 0.5) * 0.3
    move = (torch.rand(n, 2) - 0.5) * 0.5
    top = torch.stack([size * turn.cos(), -turn.sin(), move[:, 0]], 1)
    bottom = torch.stack([turn.sin(), size * turn.cos(), move[:, 1]], 1)
    grid = F.affine_grid(torch.stack([top, bottom], 1), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False) + 0.1 * torch.randn_like(x)

def small_network():
    return nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 48, 3, padding=1),
                         nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(),
                         nn.Flatten(), nn.Linear(48 * 16, 128))

untrained, encoder = small_network(), small_network()
head = nn.Sequential(nn.ReLU(), nn.Linear(128, 64))        # used only during this training
opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=1e-3)
photos = picture(X)                                        # 1,297 images, and not one label
for epoch in range(1, 31):
    for batch in torch.randperm(len(photos)).split(256):
        if len(batch) < 100: continue
        twice = torch.cat([variant(photos[batch]), variant(photos[batch])])
        z = F.normalize(head(encoder(twice)), dim=1)
        similar = (z @ z.T / 0.2).fill_diagonal_(-1e9)     # an image is not compared with itself
        twin = torch.arange(len(z)).roll(len(batch))       # where its other variant is
        loss = F.cross_entropy(similar, twin)              # "which one is your twin?"
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 10 == 0: print(f"epoch {epoch}: loss {loss.item():.2f}")

@torch.no_grad()
def features(network, A): return 8 * F.normalize(network(picture(A)), dim=1).numpy()

for name, net in {"untrained network": untrained, "self-supervised": encoder}.items():
    A, A_test = features(net, X), features(net, X_test)
    few = average(lambda c: fit(A[c], y[c]).score(A_test, y_test))
    print(f"{name:18s} 40 labels {few:.1%}   all the labels {fit(A, y).score(A_test, y_test):.1%}")
```
```text
epoch 10: loss 4.11
epoch 20: loss 3.72
epoch 30: loss 3.50
untrained network  40 labels 66.7%   all the labels 97.4%
self-supervised    40 labels 83.2%   all the labels 98.8%
```

Due confronti da leggere con calma.

- **Con 40 etichette**: 83,2% contro il 66,7% della stessa rete senza pre-training, e contro il 74,7% sui pixel. I vettori sono diventati più utili senza che nessuno abbia detto che cos'è un 7.
- **Con tutte le etichette**: la differenza si riduce a un punto o poco più. Se le etichette abbondano, il pre-training conta molto meno.

### Passo 5: scegliere le 40 immagini

`typical` prende l'immagine più vicina al centro di ogni gruppo di k-means. `uncertain` parte da 20 immagini a caso, poi chiede 10 alla volta quelle con il margine più piccolo.

```python
from sklearn.cluster import KMeans

def typical(A, n, seed):                                   # one image from the middle of each group
    groups = KMeans(n, n_init=3, random_state=seed).fit(A)
    return groups.transform(A).argmin(0)                   # the closest to each centre

def uncertain(A, n, seed, start=20):                       # 20 at random, then the hardest ones
    chosen = list(draw(start, seed))
    while len(chosen) < n:
        p = np.sort(fit(A[chosen], y[chosen]).predict_proba(A), axis=1)
        margin = p[:, -1] - p[:, -2]                       # small: it hesitates between two digits
        margin[chosen] = 9
        chosen += list(np.argsort(margin)[:10])            # ask the person for these ten
    return chosen

ways = {"at random": lambda A, n, seed: draw(n, seed), "typical": typical, "uncertain": uncertain}
for name, pick in ways.items():
    print(f"{name:10s}", end="")
    for n in (40, 200):
        chosen = [pick(X, n, seed) for seed in range(10)]
        mark = np.mean([fit(X[c], y[c]).score(X_test, y_test) for c in chosen])
        print(f"   {n} labels {mark:.1%}", end="")
    print()
```
```text
at random    40 labels 74.7%   200 labels 93.1%
typical      40 labels 88.9%   200 labels 94.8%
uncertain    40 labels 83.0%   200 labels 96.4%
```

Con 40 etichette vincono le tipiche: 88,9% contro 74,7%. **Quattordici punti gratis**, senza cambiare modello, solo scegliendo che cosa mostrare alla persona. Con 200 etichette passano avanti le incerte.

Ha senso: un principiante impara dagli esempi classici, un esperto dai casi difficili. Quando il modello non sa ancora niente, la sua incertezza è solo confusione.

### Passo 6: tutto insieme

Ora combiniamo: i vettori del passo 4, le 40 immagini tipiche scelte su quei vettori, il grafo del passo 3 costruito con quei vettori.

```python
both = neighbour_graph(np.r_[A, A_test])                   # the graph, on self-supervised features
marks = []
for seed in range(10):
    c = typical(A, 40, seed)                               # 40 typical images, labelled by a person
    marks.append((spread(both, c, y[c])[len(X):] == y_test).mean())
print(f"features + typical images + graph, 40 labels: {np.mean(marks):.1%}, worst {min(marks):.1%}")
```
```text
features + typical images + graph, 40 labels: 97.6%, worst 96.4%
```

![Che cosa si può fare con quaranta etichette, e il confronto con averle tutte](figures/ladder.it.svg)

*Accuracy media sulle 500 immagini di test.*

**97,6% con 40 etichette**, contro il 97,8% del training normale che ne usa 1.297. E anche la peggiore delle dieci prove è al 96,4%: è sparita pure la fortuna.

Non aspettarti un miracolo simile ovunque. Le cifre sono ordinate, centrate, tutte della stessa grandezza. La lezione da portare via è un'altra: ogni idea prende un'informazione diversa dai dati senza etichetta, e per questo **si sommano**.

### Passo 7: regole che votano

Cambiamo problema: 3.000 messaggi, da dividere in urgenti e non urgenti, e cinque regole scritte da chi lavora al servizio clienti. Nella simulazione sappiamo quanto è affidabile ognuna (`accuracy`), ma il metodo non lo vede: lo stima da solo, dagli accordi.

```python
urgent = rng.random(3000) < 0.3                            # 3,000 messages: this column is hidden
accuracy = np.array([0.95, 0.85, 0.70, 0.60, 0.60])        # and so is this: how good each rule is
speaks = rng.random((3000, 5)) < [0.30, 0.50, 0.80, 0.90, 0.90]          # a rule may say nothing
right = rng.random((3000, 5)) < accuracy
votes = np.where(speaks, np.where(right, 1, -1) * np.where(urgent, 1, -1)[:, None], 0)

p = 0.5 + 0.5 * votes.sum(1) / np.maximum(np.abs(votes).sum(1), 1)       # start: a simple majority
for _ in range(30):
    agree = np.where(votes == 1, p[:, None], 1 - p[:, None])             # is each vote right?
    trust = (agree * speaks).sum(0) / speaks.sum(0)        # accuracy of each rule, estimated
    evidence = votes @ np.log(trust / (1 - trust)) + np.log(p.mean() / (1 - p.mean()))
    p = 1 / (1 + np.exp(-evidence))                        # votes weighed by trust
tie = rng.random(3000) < 0.5
simple = np.where(votes.sum(1) == 0, tie, votes.sum(1) > 0)
print("true accuracy     ", accuracy, "\nestimated accuracy", trust.round(2))
print(f"majority {(simple == urgent).mean():.1%},",
      f"weighed by trust {((p > 0.5) == urgent).mean():.1%}")
```
```text
true accuracy      [0.95 0.85 0.7  0.6  0.6 ]
estimated accuracy [0.95 0.87 0.69 0.61 0.6 ]
majority 76.3%, weighed by trust 85.2%
```

Confronta le prime due righe: senza vedere **una sola risposta giusta**, il metodo ha ricostruito l'affidabilità di ogni regola con un errore massimo di due punti. Pesando i voti si passa dal 76,3 all'85,2%.

Funziona perché le regole sbagliano **indipendentemente** l'una dall'altra. Se due regole fossero la stessa scritta in due modi, andrebbero sempre d'accordo e sembrerebbero affidabilissime.

Per eseguirlo: `python learn.py run 31`.

## In produzione

### Con scikit-learn

Self-training e grafo sono già pronti. La convenzione è scrivere `-1` dove l'etichetta manca.

```python
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

partial = np.full(len(X), -1)                              # -1 means "nobody has labelled it"
c = typical(X, 40, seed=0)
partial[c] = y[c]

spreading = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(X, partial)
training = SelfTrainingClassifier(LogisticRegression(max_iter=2000), criterion="k_best", k_best=50)
print(spreading.score(X_test, y_test), training.fit(X, partial).score(X_test, y_test))
```

Il grafo arriva al 95,6%. `SelfTrainingClassifier` si ferma al 65,6%, **peggio** di non usarlo: sceglie i più sicuri in assoluto, non per ogni classe, ed è di nuovo il problema del passo 2. Se lo usi, controlla quante pseudo-label riceve ognuna.

### Da dove cominciare, in un progetto vero

1. **Un modello già addestrato da altri.** Per immagini e testi non rifare il passo 4 da zero: prendi un modello self-supervised pubblico, che ha visto milioni di esempi, e usa i suoi vettori. È quasi sempre il guadagno più grande, e costa un'ora di lavoro.
2. **Scegli bene che cosa etichettare.** Prima le tipiche, poi le incerte.
3. **Etichetta altre 200 cose.** Sembra banale, ma spesso batte una settimana di metodi raffinati.
4. **Solo dopo** aggiungi self-training o grafo.

| Metodo | Quando conviene | A che cosa stare attenti |
|---|---|---|
| **Modello pre-addestrato** | Immagini, testi, suoni | Il suo mondo somiglia al tuo? |
| **Active learning** | Puoi scegliere che cosa etichettare | Il test set va estratto a parte |
| **Self-training** | Il modello di partenza è già discreto | Classi che spariscono |
| **Grafo** | Archivio fisso, somiglianze affidabili | Non accetta facilmente dati nuovi |
| **Weak supervision** | Ci sono esperti, regole, vecchi sistemi | Regole che si copiano a vicenda |

Nelle reti neurali il self-training ha una variante molto usata, **FixMatch**: la pseudo-label si calcola su una versione dell'immagine appena ritoccata, e si pretende la stessa risposta su una versione molto rovinata. Unisce le pseudo-label alle varianti del passo 4.

### Farsi aiutare da un LLM

Oggi si può chiedere una prima etichetta a un modello linguistico: "questo messaggio è urgente?". È weak supervision con una regola molto brava. Valgono le stesse cautele: etichetta a mano 200 esempi a caso, misura quanto sbaglia e **su quali casi**, poi decidi. Controlla anche se le condizioni d'uso del servizio ti permettono di addestrare un modello con le sue risposte, e se puoi mandargli quei dati.

### Quanto costa un'etichetta

Un conto da fare prima di iniziare. Se una persona impiega 5 minuti per radiografia, 1.300 etichette sono 108 ore di lavoro. Quaranta sono poco più di 3 ore. Ma se bastano 5 secondi a immagine, 1.300 etichette si fanno in meno di due ore, e tutta questa lezione non serve.

### Prima le istruzioni, poi le etichette

Fai etichettare gli stessi 50 esempi a due persone. Se su 10 non sono d'accordo, il problema non è il modello: è la domanda. Scrivi una pagina di istruzioni con i casi dubbi, e solo dopo parti con il resto.

## Errori tipici

**Prendi il test set tra le immagini scelte con l'active learning.** Sono le più difficili o le più tipiche, non un campione della realtà. Estrai il test set a caso, per primo, e non toccarlo più.

**Accetti pseudo-label senza contarle per classe.** L'accuracy media può sembrare discreta mentre due classi sono sparite. Stampa sempre quante ne riceve ognuna.

**I dati senza etichetta vengono da un altro posto.** Se nell'archivio ci sono anche lettere, il self-training le trasformerà in cifre con grande sicurezza. Prima togli gli intrusi, con quello che hai visto sull'anomaly detection.

**Crei varianti che cambiano la risposta.** Un 6 capovolto è un 9. Prima di decidere come modificare le immagini, chiediti se una persona darebbe ancora la stessa etichetta.

**Mostri un risultato solo.** Con 40 etichette la fortuna vale 14 punti. Ripeti con estrazioni diverse e riporta media e caso peggiore.

**Continui a raffinare invece di etichettare.** Se la persona è disponibile e il lavoro è veloce, altre 200 etichette sono la mossa migliore, la più noiosa e la più ignorata.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Semi-supervised learning | Usare insieme pochi esempi etichettati e molti senza etichetta |
| Self-training | Il modello etichetta da solo gli esempi di cui è sicuro |
| Pseudo-label | Un'etichetta data dal modello, non da una persona |
| Grafo dei vicini | Ogni esempio collegato a quelli che gli somigliano di più |
| Label spreading | Le etichette note che scorrono lungo il grafo |
| Apprendimento trasduttivo | Impara a rispondere solo sugli esempi che ha già davanti |
| Self-supervised learning | Un compito le cui risposte si ricavano dai dati stessi |
| Contrastive learning | Avvicinare le varianti della stessa cosa, allontanare le altre |
| Convoluzione | Un piccolo filtro che scorre su tutta l'immagine |
| Active learning | Scegliere quali esempi far etichettare |
| Margine | La distanza tra le due risposte più probabili |
| Weak supervision | Combinare regole o fonti imperfette al posto delle etichette |

## Esercizio: Quaranta etichette, usate bene

I quattro ingranaggi della lezione, uno per ogni idea.

- **`balanced_pseudo_labels`** accetta le risposte più sicure, ma lo stesso numero per ogni classe. *Suggerimento: per ogni classe considera solo le immagini a cui il modello dà proprio quella risposta.*
- **`spread`** fa scorrere le etichette sul grafo. *Suggerimento: a ogni giro `F = alpha * S @ F + (1 - alpha) * Y`.*
- **`most_uncertain`** sceglie che cosa far etichettare. *Suggerimento: ordina per margine, la differenza tra le due probabilità più alte.*
- **`weighted_vote`** unisce regole imperfette. *Suggerimento: una regola giusta con probabilità $a$ pesa $\ln(a / (1 - a))$; chi tace vale 0.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 31
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Tre regole votano: la prima, giusta nel 90% dei casi, dice "urgente"; le altre due, giuste nel 70%, dicono "no". Chi vince, se urgenti e non urgenti sono ugualmente frequenti? *Suggerimento: $\ln 9 = 2{,}2$ e $\ln 2{,}33 = 0{,}85$.*
2. **Gli intrusi.** Aggiungi alle immagini senza etichetta 300 immagini di puro rumore e ripeti `self_training` bilanciato. Quanto si perde? *Suggerimento: puoi generarle con `rng.random((300, 64))`. Poi prova a toglierle guardando la distanza dal quinto vicino.*
3. **Prima tipiche, poi incerte.** Scrivi una strategia che prenda 40 immagini tipiche e poi 160 incerte. Batte tutte e due le altre con 200 etichette? *Suggerimento: in `uncertain` sostituisci soltanto le 20 di partenza.*
4. **Varianti sbagliate.** Nel passo 4 porta la rotazione fino a 180 gradi. Che cosa succede, e quali cifre si confondono di più? *Suggerimento: guarda separatamente l'accuracy di 6 e 9.*

**Hai finito quando** hai preso un dataset tuo di almeno 500 elementi, ne hai etichettati 50 scegliendoli bene e altri 100 a caso per il test, e hai un grafico che confronta il training normale con almeno due metodi di questa lezione, su cinque estrazioni diverse.

## Mettiti alla prova

**1. Nel self-training il modello aggiunge da solo tutte le immagini di cui è sicuro. Perché qui il risultato crolla dal 75 al 46%?**

- **A.** Le immagini senza etichetta sono sempre dannose
- **B.** Le cifre su cui parte più sicuro si prendono tutto il training, e le altre spariscono
- **C.** La soglia dell'80% è troppo alta

<details>
<summary>Risposta</summary>

**B.** Più esempi riceve una cifra, più il modello ne diventa sicuro, e ne aggiunge altri. Un numero uguale per ogni cifra spezza il circolo.

</details>

**2. Da dove arriva la risposta giusta nel self-supervised learning?**

- **A.** Da un altro modello più grande
- **B.** Dai dati stessi: per esempio, sapere quali due varianti vengono dalla stessa immagine
- **C.** Da persone pagate per etichettare

<details>
<summary>Risposta</summary>

**B.** Le varianti le abbiamo create noi, quindi la risposta si conosce senza chiedere a nessuno.

</details>

**3. Hai budget per 40 etichette e non hai ancora nessun modello. Quali immagini fai etichettare?**

- **A.** Quelle tipiche, una per ogni gruppo di immagini simili
- **B.** Quelle su cui il modello è più incerto
- **C.** Le prime 40 dell'archivio

<details>
<summary>Risposta</summary>

**A.** All'inizio l'incertezza di un modello che non sa niente non è un buon consiglio. Le tipiche coprono tutti i casi.

</details>

**4. Due regole votano "urgente" e tre votano "non urgente". Può vincere "urgente"?**

- **A.** No, vince la maggioranza
- **B.** Sì, se le due regole sono molto più affidabili
- **C.** Solo se una persona controlla

<details>
<summary>Risposta</summary>

**B.** Una regola giusta il 95% delle volte pesa come sette regole giuste il 60% delle volte.

</details>

**5. Hai scelto con l'active learning le immagini da etichettare. Puoi usarne una parte come test set?**

- **A.** Sì, sono etichette come le altre
- **B.** Sì, se sono almeno 100
- **C.** No: sono i casi più difficili, non un campione dei casi veri

<details>
<summary>Risposta</summary>

**C.** Il voto deve descrivere il mondo com'è. Il test set si estrae a caso, sempre, e si mette da parte per primo.

</details>

## Per approfondire

- [scikit-learn: Semi-supervised learning](https://scikit-learn.org/stable/modules/semi_supervised.html)
- [A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709)
- [Lilian Weng: Learning with not Enough Data](https://lilianweng.github.io/posts/2021-12-05-semi-supervised/)

---

[← 30. Fine-tuning di un transformer con Hugging Face](../30-finetuning-transformers/README.it.md) &nbsp;·&nbsp; [32. Fine-tuning con LoRA →](../32-lora-finetuning/README.it.md)
