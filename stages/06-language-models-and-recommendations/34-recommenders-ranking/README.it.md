[ML Engineer from scratch](../../../README.it.md) / [Modelli di linguaggio e raccomandazioni](../README.it.md)

# Sistemi di raccomandazione: scegliere che cosa mostrare

Seicento film, dieci posti sullo schermo. Costruisci un sistema che impara i gusti da chi ha visto cosa, funziona anche con i film appena usciti e non si fa ingannare dai clic.

[English](README.md) · Italiano &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/34-recommenders-ranking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/recommenders-ranking)

## A cosa serve

È sera, apri un'app di film e hai seicento titoli davanti. Li scorri per venti minuti, non scegli niente e spegni. All'app sarebbe bastato mettere quello giusto tra i primi dieci.

Un **sistema di raccomandazione** fa questo: per ogni persona sceglie poche cose da mostrare tra tantissime. Lo usano i negozi online, la musica, i social, i siti di annunci di lavoro. È uno degli usi del machine learning che si trovano più spesso nelle aziende, perché l'effetto sui ricavi si misura subito.

Sembra una classificazione, "gli piacerà, sì o no?", ma ci sono tre complicazioni che finora non hai incontrato:

- **quasi tutti i dati mancano**: ogni persona ha visto una ventina di film su seicento;
- **conta l'ordine**: un buon consiglio al decimo posto vale poco, perché pochi arrivano fin lì;
- **il modello crea i propri dati**: domani le persone cliccheranno su ciò che il modello mostra oggi.

In questa lezione costruisci un sistema completo su 2.000 persone e 600 film. Parti da una baseline più difficile da battere di quanto sembri, quella dei più visti, e arrivi a consigliare film che nessuno ha ancora guardato.

## Come funziona

### Una tabella quasi vuota

Metti le persone nelle righe, i film nelle colonne e un segno dove qualcuno ha visto qualcosa.

![La tabella delle visioni](figures/matrix.it.svg)

*Riempire le caselle vuote con un punteggio: è tutto qui il problema.*

Un voto da 1 a 5 stelle è un **feedback esplicito**: chiaro, ma quasi nessuno lo lascia. Una visione, un clic, un acquisto sono **feedback impliciti**: abbondanti ma ambigui. Una casella vuota non vuol dire "non gli piace". Quasi sempre vuol dire "non sa che esiste".

### Un vettore per persona, un vettore per film

Nella lezione sugli embedding hai rappresentato le parole con vettori di numeri. Qui fai lo stesso con le persone e con i film, nello **stesso spazio**, in modo che una persona punti verso i film che le piacciono.

![Persone e film come frecce](figures/space.it.svg)

*Ada è vicina alla commedia, un po' meno al cartone, lontana dall'horror.*

Il punteggio è il prodotto scalare, più un numero che dice quanto il film piace in generale:

$$
s_{ui} = \mathbf{p}_u \cdot \mathbf{q}_i + b_i
$$

Si legge: il punteggio $s$ della persona $u$ per il film $i$ è il prodotto scalare tra il vettore della persona $\mathbf{p}_u$ e quello del film $\mathbf{q}_i$, più la popolarità di base $b_i$. Con $\mathbf{p} = (2, 1)$, $\mathbf{q} = (1{,}5,\ 0{,}5)$ e $b = 0{,}2$ viene $3 + 0{,}5 + 0{,}2 = 3{,}7$.

Nessuno decide che cosa significano i numeri del vettore: li trova il training. Il metodo si chiama **matrix factorization**, perché ricostruisce la tabella grande a partire da due tabelle piccole, una per le persone e una per i film.

### Imparare da un confronto

Che cosa chiedi al modello, se sai solo che cosa è stato visto? Un confronto. Prendi un film che Ada ha visto, uno a caso che non ha visto, e chiedi che il primo abbia un punteggio più alto:

$$
L = -\log \sigma\left(s_{ui} - s_{uj}\right)
$$

$i$ è il film visto, $j$ quello a caso e $\sigma$ è la sigmoide, che trasforma la differenza in un numero tra 0 e 1. Se la differenza è $2$, la loss vale $-\log(0{,}88) = 0{,}13$. Se è $-2$, cioè l'ordine è sbagliato, sale a $2{,}13$. Si chiama **BPR**, *Bayesian Personalized Ranking*.

Ogni tanto il film "a caso" ad Ada piacerebbe, e il modello viene corretto a torto. Con seicento film succede di rado e, in media, il segnale buono vince.

### Misurare una lista

Per l'esame nascondi le ultime 4 visioni di ogni persona e chiedi al modello 10 film. La **recall@10** è la quota dei film nascosti che compaiono in quei 10.

Alla recall però non importa se il film giusto è primo o decimo. Per questo c'è il **DCG**, che dà a ogni posizione un peso sempre più piccolo:

$$
\text{DCG} = \sum_{k=1}^{10} \frac{g_k}{\log_2(k+1)} \qquad \text{NDCG} = \frac{\text{DCG}}{\text{DCG ideale}}
$$

$g_k$ vale 1 se il film in posizione $k$ è giusto, 0 altrimenti. Il DCG ideale è quello della lista perfetta, con tutti i film giusti in cima: dividendo, l'**NDCG** sta sempre tra 0 e 1.

![Il peso di ogni posizione](figures/discount.it.svg)

*Al terzo posto un film giusto vale metà, al decimo meno di un terzo.*

### E i film appena usciti?

Un film nuovo non ha visioni, quindi il suo vettore non è mai stato addestrato. È il **cold start**, la partenza a freddo, e vale anche per chi si è appena iscritto.

Il rimedio è ricavare il vettore dalla **descrizione**: genere, durata, trama, regista. Due reti separate leggono una la persona e l'altra il film, e si incontrano solo alla fine.

![Il modello a due torri](figures/towers.it.svg)

*Se un film ha una descrizione, ha un vettore, anche il giorno dell'uscita.*

Si chiama **two-tower model**. Ha anche un vantaggio pratico: i vettori dei film si calcolano una volta sola e si conservano. Quando arriva una persona basta calcolare il suo e cercare i più vicini.

### Prima tanti, poi pochi

Un modello che guarda centinaia di feature per ogni coppia persona-film è accurato ma lento. Su due milioni di film non ce la fai. Si lavora allora a imbuto.

![L'imbuto di un sistema di raccomandazione](figures/funnel.it.svg)

*Se un film non passa il primo taglio, il modello accurato non lo vedrà mai.*

Il **retrieval** sceglie in fretta qualche centinaio di candidati, per esempio con le due torri. Il **ranking** li ordina con un modello più pesante, di solito un gradient boosting o una rete. Alla fine arrivano le regole: togliere ciò che è già stato visto, non mostrare dieci film della stessa saga.

### I clic mentono

Il primo film in alto riceve più clic. È il migliore, o è solo il primo? La probabilità di un clic è il prodotto di due cose:

$$
P(\text{clic}) = P(\text{guarda la posizione}) \times P(\text{interesse})
$$

Se la posizione 5 viene guardata dal 28% delle persone e riceve 5 clic su 100, l'interesse vero è $0{,}05 / 0{,}28 = 0{,}18$, non $0{,}05$. Questo effetto si chiama **position bias**, e dividere per la probabilità di essere visti lo corregge.

## Scriviamo il codice

### Passo 1: persone, film e gusti

Creiamo i dati, così conosciamo la verità e possiamo controllare il modello. Ogni persona ama pochi generi, e alcuni film sono semplicemente migliori di altri. `gumbel` aggiunge un po' di caso: a volte guardiamo anche qualcosa che non è proprio il nostro genere.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

rng = np.random.default_rng(0)
USERS, ITEMS, GENRES = 2000, 600, 6
genre = rng.integers(0, GENRES, ITEMS)
quality = rng.normal(0, .6, ITEMS)                          # some films are simply better
taste = rng.dirichlet(np.full(GENRES, .4), USERS)           # each person likes a few genres
appeal = 6 * taste[:, genre] + quality + rng.normal(0, .3, (USERS, ITEMS))

def choose(scores, k):                                      # k films, the better ones more often
    noise = rng.gumbel(size=scores.shape)
    return np.argsort(-(scores + noise), axis=1)[:, :k]

watched = choose(appeal, 24)                                # what everybody watched, in order
train, valid = watched[:, :20], watched[:, 20:]             # the last 4 are the exam
seen = np.zeros((USERS, ITEMS), bool)
seen[np.arange(USERS)[:, None], train] = True
print(f"{USERS} people, {ITEMS} films, table filled at {seen.mean():.1%}")
```
```text
2000 people, 600 films, table filled at 3.3%
```

La tabella è piena al 3,3%. Quelle vere sono spesso molto più vuote, ben sotto l'1%.

`train` contiene le prime 20 visioni di ogni persona, `valid` le ultime 4. La divisione rispetta il tempo: si impara dal passato e si prevede il futuro.

### Passo 2: la misura e la baseline

`report` calcola recall e NDCG, più un terzo numero: quanti film diversi compaiono in almeno una lista.

```python
def ndcg(recommended, liked):
    """1 if the liked ones are all at the top, less if they are further down."""
    hits = [1 if r in liked else 0 for r in recommended]
    gain = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    best = sum(1 / np.log2(i + 2) for i in range(min(len(liked), len(recommended))))
    return gain / best

print("liked first:  ", round(ndcg([7, 1, 2, 3], {7}), 2))
print("liked third:  ", round(ndcg([1, 2, 7, 3], {7}), 2))
print("two out of 2: ", round(ndcg([7, 8, 2, 3], {7, 8}), 2))

def top(scores, k=10):                                      # best k, without those already seen
    return np.argsort(-np.where(seen, -np.inf, scores), axis=1)[:, :k]

def report(name, scores):
    best = top(scores)
    recall = np.mean([len(set(b) & set(v)) / len(v) for b, v in zip(best, valid)])
    quality_ = np.mean([ndcg(b, set(v)) for b, v in zip(best, valid)])
    print(f"{name:18} recall@10 {recall:.1%}   NDCG@10 {quality_:.3f}   "
          f"films ever shown {len(np.unique(best))}/{ITEMS}")

popular = np.bincount(train.ravel(), minlength=ITEMS).astype(float)
report("at random", rng.random((USERS, ITEMS)))
report("most watched", np.tile(popular, (USERS, 1)))
```
```text
liked first:   1.0
liked third:   0.5
two out of 2:  1.0
at random          recall@10 1.8%   NDCG@10 0.014   films ever shown 600/600
most watched       recall@10 4.8%   NDCG@10 0.036   films ever shown 15/600
```

Consigliare i più visti a tutti quasi triplica la recall rispetto al caso, da 1,8% a 4,8%, senza nessun modello. È la baseline da battere, e nei progetti veri capita spesso di non riuscirci al primo tentativo.

Ha un difetto evidente: in tutto mostra 15 film su 600. Gli altri restano invisibili.

Non spaventarti per i valori bassi. Indovinare *esattamente* quali 4 film guarderà una persona, tra 600, è difficilissimo. Qui contano i confronti tra modelli, non il numero assoluto.

### Passo 3: matrix factorization

`Factors` è la formula del punteggio, `fit` il training loop con la loss a confronto. `weight_decay` tiene piccoli i vettori: senza, il modello imparerebbe a memoria.

```python
class Factors(nn.Module):
    """A vector for each person, one for each film. The score is their dot product."""
    def __init__(self, dim=16):
        super().__init__()
        self.user, self.item = nn.Embedding(USERS, dim), nn.Embedding(ITEMS, dim)
        self.bias = nn.Embedding(ITEMS, 1)
        for e in (self.user, self.item): nn.init.normal_(e.weight, std=.1)
        nn.init.zeros_(self.bias.weight)
    def forward(self, u, i):
        return (self.user(u) * self.item(i)).sum(-1) + self.bias(i).squeeze(-1)

def fit(model, steps=1500):
    people = torch.arange(USERS).repeat_interleave(train.shape[1])
    films = torch.tensor(train.ravel())
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.3)
    for _ in range(steps):
        b = torch.randint(0, len(people), (2048,))
        u, yes, no = people[b], films[b], torch.randint(0, ITEMS, (2048,))
        loss = -F.logsigmoid(model(u, yes) - model(u, no)).mean()       # watched beats random
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (model.user.weight @ model.item.weight.T + model.bias.weight.T).numpy()

torch.manual_seed(0)
factors = Factors()
scores = fit(factors)
report("factorisation", scores)
```
```text
factorisation      recall@10 12.5%   NDCG@10 0.095   films ever shown 494/600
```

![Tre sistemi a confronto](figures/scores.it.svg)

*Più del doppio dei film indovinati, e un catalogo quasi intero al lavoro.*

La recall passa da 4,8% a 12,5%. I film mostrati passano da 15 a 494, perché ora ogni persona ha la sua lista. Al modello non abbiamo mai detto che cosa sia un genere.

### Passo 4: che cosa ha imparato

Se due film piacciono alle stesse persone, i loro vettori puntano nella stessa direzione. Cerchiamo i cinque più simili a ogni film, con il coseno.

```python
v = F.normalize(factors.item.weight.detach(), dim=1)
similar = (v @ v.T).fill_diagonal_(-1)
for film in (0, 1, 2):
    near = similar[film].topk(5).indices.numpy()
    print(f"film {film} (genre {genre[film]}): most similar {near}, genres {genre[near]}")
share = (genre[similar.topk(5, dim=1).indices.numpy()] == genre[:, None]).mean()
print(f"neighbours of the same genre: {share:.0%}   by chance: {1 / GENRES:.0%}")
```
```text
film 0 (genre 5): most similar [433 343  53 135 114], genres [5 5 5 5 5]
film 1 (genre 3): most similar [211 498 480 120 411], genres [3 3 3 3 3]
film 2 (genre 3): most similar [478 498 493 486 156], genres [3 3 3 3 3]
neighbours of the same genre: 100%   by chance: 17%
```

I vicini sono **sempre** dello stesso genere, contro il 17% del caso. Il modello ha scoperto i generi guardando soltanto chi ha visto cosa.

È così che nascono sezioni come "Perché hai visto...": non serve conoscere la persona, basta il film che ha appena finito. Con dati veri i gruppi sono meno netti, perché i gusti non si dividono in sei caselle.

### Passo 5: due torri per i film nuovi

Facciamo finta che gli ultimi 100 film siano appena usciti: li togliamo dal training. La torre del film riceve la descrizione, che qui è il genere più quattro numeri senza significato.

La loss sfrutta un trucco. Prendi 512 coppie persona-film e calcola il punteggio di ogni persona con **tutti** i 512 film del gruppo. Quello giusto sta sulla diagonale della tabella, gli altri fanno da esempi negativi, gratis.

```python
new = np.arange(ITEMS - 100, ITEMS)                         # 100 films nobody has watched yet
old_only = ~np.isin(train.ravel(), new)
people = torch.tensor(np.repeat(np.arange(USERS), 20)[old_only])
films = torch.tensor(train.ravel()[old_only])
described = np.hstack([np.eye(GENRES)[genre], rng.normal(size=(ITEMS, 4))])   # genre + noise
described = torch.tensor(described, dtype=torch.float32)

class TwoTowers(nn.Module):
    """One tower reads the person, the other the film's description: new films work too."""
    def __init__(self, dim=16):
        super().__init__()
        self.person = nn.Embedding(USERS, dim)
        self.film = nn.Sequential(nn.Linear(described.shape[1], 32), nn.ReLU(), nn.Linear(32, dim))
        nn.init.normal_(self.person.weight, std=.1)

torch.manual_seed(0)
towers = TwoTowers()
opt = torch.optim.AdamW(towers.parameters(), lr=.01, weight_decay=.3)
for _ in range(1500):
    b = torch.randint(0, len(people), (512,))
    table = towers.person(people[b]) @ towers.film(described[films[b]]).T     # 512 x 512
    loss = F.cross_entropy(table, torch.arange(512))        # the right film among those of others
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    cold = (towers.person.weight @ towers.film(described[new]).T).numpy()

likes = appeal[:, new] > np.quantile(appeal[:, new], .9, axis=1)[:, None]     # each one's top 10%
first = np.argsort(-cold, axis=1)[:, :10]
print("new films, liked among the 10 suggested:")
print(f"  two towers      {np.take_along_axis(likes, first, 1).mean():.0%}")
print(f"  factorisation   {likes.mean():.0%}   (it has no vector for them: as good as chance)")
```
```text
new films, liked among the 10 suggested:
  two towers      47%
  factorisation   10%   (it has no vector for them: as good as chance)
```

Per ogni persona chiamiamo "graditi" i 10 film nuovi che le piacerebbero di più. Con le due torri quasi metà dei consigli è gradita, il 47%. La matrix factorization di quei film non sa niente e può solo tirare a caso: 10%.

Non arriviamo al 100% perché la descrizione dice il genere ma non se il film è bello. Lo scopriremo solo quando qualcuno lo guarderà.

### Passo 6: correggere i clic

Dieci film, dal meno al più interessante, messi in pagina proprio in quest'ordine: il peggiore in cima. `seen_place` dice quante persone guardano ogni posizione.

```python
seen_place = 1 / np.arange(1, 11) ** 0.8                    # how many people look at each position
print("looked at, by position:", seen_place.round(2))
interest = np.array([.10, .12, .14, .16, .18, .20, .22, .24, .26, .28])       # true click rates
shown_first = np.arange(10)                                 # today's order: the worst on top
clicks = rng.binomial(100_000, seen_place * interest)
naive = clicks / 100_000
fixed = clicks / (100_000 * seen_place)                     # each click counts 1 / probability
print("true interest:      ", interest)
print("clicks / shown:     ", naive.round(3))
print("corrected:          ", fixed.round(3))
print("best film, clicks alone:", naive.argmax(), "  corrected:", fixed.argmax())
```
```text
looked at, by position: [1.   0.57 0.42 0.33 0.28 0.24 0.21 0.19 0.17 0.16]
true interest:       [0.1  0.12 0.14 0.16 0.18 0.2  0.22 0.24 0.26 0.28]
clicks / shown:      [0.101 0.068 0.058 0.051 0.051 0.047 0.047 0.045 0.044 0.044]
corrected:           [0.101 0.119 0.14  0.155 0.183 0.198 0.223 0.237 0.255 0.277]
best film, clicks alone: 0   corrected: 9
```

![Clic e interesse vero](figures/position.it.svg)

*Dai clic grezzi l'ordine esce esattamente al contrario.*

Il film 0, il meno interessante, riceve il 10% dei clic e sembra il migliore. Se addestri su questi dati, il modello lo rimette in cima e la pagina resta sbagliata per sempre. Dopo la correzione i valori tornano vicini a quelli veri e vince il film 9.

Nella realtà `seen_place` non lo conosci. Per stimarlo si scambia l'ordine di qualche risultato per una piccola parte del traffico, e si guarda quanto cambiano i clic dello **stesso** film in posizioni diverse.

### Passo 7: lasciare spazio al caso

Un negozio ha venti posti in vetrina. Ogni mese ci mette i film che crede migliori e impara solo da quelli. `explore` è la quota di posti lasciata al caso.

```python
def month_after_month(explore, months=8):
    """Every month the model learns only from what it showed."""
    r = np.random.default_rng(0)
    shown, liked = np.ones(ITEMS), np.full(ITEMS, .5)       # a mild initial guess
    true = 1 / (1 + np.exp(-quality * 2))                   # how much each film is really liked
    for m in range(months):
        guess = liked / shown
        place = np.argsort(-guess)[:20]                     # twenty places in the shop window
        k = int(20 * explore)                               # places left to chance
        if k:
            place[-k:] = r.choice(ITEMS, k, replace=False)
        for i in place:
            shown[i] += 50; liked[i] += r.binomial(50, true[i])
    final = np.argsort(-(liked / shown))[:20]
    return true[final].mean(), (shown > 1).sum()

for explore in (0, .1, .3):
    good, tried = month_after_month(explore, 40)
    print(f"explore {explore:3.0%}: films tried {tried:3}, liked, on average, {good:.0%}")
best = np.sort(1 / (1 + np.exp(-quality * 2)))[-20:]
print(f"the best possible 20: {best.mean():.0%}")
```
```text
explore  0%: films tried  48, liked, on average, 70%
explore 10%: films tried 101, liked, on average, 79%
explore 30%: films tried 210, liked, on average, 87%
the best possible 20: 92%
```

Senza esplorazione prova 48 film su 600, si accontenta dei primi decenti e si ferma al 70% di gradimento. Con tre posti su dieci lasciati al caso ne prova 210 e arriva all'87%, vicino al massimo possibile, 92%.

Il meccanismo che blocca il primo caso è un **feedback loop**: il modello mostra ciò che conosce, quindi conosce solo ciò che mostra. L'esplorazione però ha un prezzo, perché quei posti a caso intanto rendono meno. Per questo nella pratica se ne usano pochi, e spesso si preferiscono i film su cui il modello è più incerto a quelli presi davvero a caso.

Per eseguirlo: `python learn.py run 34`.

## In produzione

### Matrix factorization in due righe

La libreria `implicit` è fatta per i feedback impliciti. Vuole una tabella **sparsa**, cioè un formato che memorizza solo le caselle piene:

```python
import numpy as np
import implicit
from scipy.sparse import csr_matrix

rows = np.repeat(np.arange(USERS), 20)
views = csr_matrix((np.ones(train.size), (rows, train.ravel())), shape=(USERS, ITEMS))

model = implicit.als.AlternatingLeastSquares(factors=64)
model.fit(views)
films, scores = model.recommend(0, views[0], N=10)          # already watched films are left out
```

**ALS** (*Alternating Least Squares*) è un altro modo di trovare gli stessi vettori: tiene fermi i film e aggiorna le persone, poi fa il contrario, e ricomincia. È veloce e regge bene i dati grandi, tanto che c'è anche in Spark.

### Il modello che ordina

Per il ranking il gradient boosting che già conosci funziona molto bene. Cambia una cosa sola: gli dici quali righe appartengono alla stessa lista, e lui impara a ordinarle.

```python
from lightgbm import LGBMRanker

# one row per person-film pair: score of the first stage, age of the film, hour, device...
ranker = LGBMRanker(objective="lambdarank", n_estimators=300)
ranker.fit(X, clicked, group=films_per_list)                # e.g. [100, 100, 80]: three lists
order = ranker.predict(candidates).argsort()[::-1]
```

**LambdaRank** dà più peso agli scambi che migliorano l'NDCG: correggere un errore in cima alla lista conta più che correggerne uno in fondo.

Tra le feature ci sono quelle che il primo stadio non può usare: l'ora, il dispositivo, che cosa ha guardato la persona negli ultimi minuti. Questi ultimi arrivano dal feature store della lezione sullo streaming.

### Trovare i vicini in fretta

Con milioni di film anche un prodotto scalare per ciascuno diventa lento. Librerie come **FAISS** costruiscono un **indice**: dividono i vettori in zone e cercano solo in quelle più promettenti. Ogni tanto sfugge un risultato buono, ma la ricerca è molte volte più veloce. Si chiama **ricerca approssimata dei vicini**, *approximate nearest neighbours* o ANN. Se usi già Postgres, l'estensione pgvector fa lo stesso lavoro.

### Da dove cominciare

| Situazione | Che cosa fare |
|---|---|
| Pochi utenti, pochi dati | I più popolari, divisi per categoria o per zona |
| Migliaia di utenti con uno storico | Matrix factorization, calcolata ogni notte |
| Catalogo che cambia ogni giorno | Due torri, con la descrizione dei prodotti |
| Milioni di prodotti e molto traffico | Retrieval, ranking e regole finali |

Le liste possono anche essere calcolate la notte e salvate in una tabella: è un batch, costa poco e per molte aziende basta. Il tempo reale serve quando quello che la persona ha fatto cinque minuti fa cambia davvero il consiglio.

### Il voto finale lo dà un A/B test

Recall e NDCG si calcolano su visioni passate, nate con il vecchio sistema. Un modello che propone cose nuove viene punito perché nessuno poteva averle viste. Usa le misure offline per scartare le idee cattive e l'**A/B test** per scegliere tra quelle buone: metà delle persone vede il sistema vecchio, metà quello nuovo, e si confronta quello che interessa all'azienda. Per esempio quante tornano il mese dopo, non solo i clic: un titolo furbo si fa cliccare e poi delude.

## Errori tipici

**Non confrontarsi con i più popolari.** Un NDCG di 0,09 non dice niente da solo. Senza la baseline puoi festeggiare un modello che fa peggio di una classifica.

**Dividere le visioni a caso.** Se nel training finiscono visioni successive a quelle dell'esame, il modello sbircia il futuro. Dividi per data.

**Consigliare ciò che è già stato comprato.** Hai preso una lavatrice e per un mese vedi lavatrici. Togli gli acquisti già fatti, tranne per i prodotti che si ricomprano, come il caffè.

**Ottimizzare solo i clic.** Il sistema impara a proporre titoli esagerati, che attirano e deludono. Aggiungi all'obiettivo quanto è stato guardato, o se la persona è tornata.

**Liste tutte uguali.** Dieci film quasi identici hanno un ottimo punteggio uno per uno, ma se il primo non piace non piace nessuno. Imponi un po' di varietà nel passaggio finale.

**Dimenticare chi arriva oggi.** Metà del traffico può venire da persone mai viste. Prepara una lista per loro, con i più popolari, e misurala a parte.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Feedback implicito | Un gusto dedotto dal comportamento: visioni, clic, acquisti |
| Matrix factorization | Ricostruire la tabella persone-prodotti con due tabelle di vettori |
| BPR | Una loss che chiede solo l'ordine giusto tra due prodotti |
| Recall@k | La quota dei prodotti giusti che compare nei primi k |
| NDCG | Come la recall, ma le prime posizioni contano di più |
| Cold start | Il problema di chi, o cosa, non ha ancora uno storico |
| Two-tower | Due reti, una per la persona e una per il prodotto, unite da un prodotto scalare |
| Retrieval | La scelta veloce di qualche centinaio di candidati |
| Ranking | L'ordinamento accurato dei candidati |
| Position bias | I clic in più dovuti solo alla posizione |
| Feedback loop | Il modello impara dai dati che ha creato lui stesso |
| Esplorazione | Mostrare apposta qualcosa di incerto, per imparare |

## Esercizio: Dai punteggi a una buona lista

Il modello dà un punteggio a ogni film. Mancano i pezzi che lo trasformano in un prodotto: scegliere, misurare, correggere, variare.

- **`recommend`** restituisce i `k` film migliori tra quelli non ancora visti. *Suggerimento: dai ai film già visti il punteggio `-np.inf`, e alla fine controlla che nessuno di loro sia rientrato.*
- **`ndcg`** misura una lista, anche quando i film valgono in modo diverso, per esempio da 1 a 5 stelle. *Suggerimento: la lista ideale si costruisce da `gains`, non dai film consigliati.*
- **`true_interest`** toglie l'effetto della posizione dai clic. *Suggerimento: un clic in un posto guardato da metà delle persone vale 2.*
- **`with_variety`** limita i film dello stesso genere. *Suggerimento: metti da parte quelli saltati. Se restano posti vuoti, è meglio un film ripetitivo che niente.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 34
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** In una lista di 5 film quelli giusti sono al secondo e al quarto posto, e in tutto i film giusti sono 2. Calcola recall@5, DCG e NDCG. *Suggerimento: i pesi delle posizioni 1, 2 e 4 sono 1, 0,63 e 0,43.*
2. **Quanti numeri per vettore.** Rifai il passo 3 con `dim` uguale a 2, 8, 32 e 128. Dove smette di migliorare la recall? *Suggerimento: i generi sono sei. Con meno numeri dei generi, qualcosa si confonde.*
3. **Più varietà.** Dai migliori 50 film di ogni persona scegline 10 con al massimo 4 dello stesso genere. Quanto NDCG perdi? *Suggerimento: scorri la lista in ordine e salta un film quando il suo genere è già al completo.*
4. **Dati veri.** Scarica MovieLens 100K, un archivio pubblico di voti a film, e considera "visto" ogni film con almeno 4 stelle. Dividi per data e confronta i più popolari con la matrix factorization. *Suggerimento: qui le persone hanno storici di lunghezza diversa, quindi `train` non può più essere una tabella rettangolare.*

**Hai finito quando** il tuo modello batte i più popolari su dati divisi per data, e sai dire che cosa vede una persona al suo primo accesso.

## Mettiti alla prova

**1. Perché una casella vuota nella tabella persone-film non vuol dire «non gli piace»?**

- **A.** Perché quasi sempre la persona quel film non l'ha mai incontrato
- **B.** Perché le caselle vuote sono errori del database
- **C.** Perché il film potrebbe essere stato cancellato

<details>
<summary>Risposta</summary>

**A.** Con i dati impliciti sai solo che cosa è stato visto. Per questo il modello impara un confronto: il film visto deve stare sopra uno preso a caso.

</details>

**2. Una lista di 10 film ne contiene uno giusto, in terza posizione. Quanto vale il DCG?**

- **A.** 1
- **B.** 0,5
- **C.** 0,33

<details>
<summary>Risposta</summary>

**B.** Il peso della posizione 3 è 1 diviso log2(3 + 1), cioè 1 diviso 2.

</details>

**3. Esce un film nuovo e nessuno l'ha ancora visto. Quale modello può consigliarlo in modo sensato?**

- **A.** La matrix factorization
- **B.** L'elenco dei più visti
- **C.** Il modello a due torri

<details>
<summary>Risposta</summary>

**C.** La torre del film parte dalla descrizione, non dalle visioni. Agli altri due serve che qualcuno lo abbia già guardato.

</details>

**4. Il film in prima posizione riceve più clic di tutti. Che cosa puoi concludere?**

- **A.** Che è il preferito
- **B.** Poco: la prima posizione riceve più clic qualunque cosa ci metti
- **C.** Che l'algoritmo funziona bene

<details>
<summary>Risposta</summary>

**B.** È il position bias. Prima di confrontare i film bisogna tenere conto di quante persone guardano ogni posizione.

</details>

**5. Perché i sistemi grandi lavorano in due fasi, retrieval e ranking?**

- **A.** Perché il modello accurato è troppo lento per passare in rassegna tutto il catalogo
- **B.** Perché due modelli sbagliano sempre meno di uno
- **C.** Per rispettare la privacy

<details>
<summary>Risposta</summary>

**A.** Un modello semplice sceglie qualche centinaio di candidati in pochi millisecondi, quello pesante ordina solo quelli.

</details>

## Per approfondire

- [Google: Recommendation Systems](https://developers.google.com/machine-learning/recommendation)
- [implicit: matrix factorization in Python](https://benfred.github.io/implicit/)
- [LightGBM: LGBMRanker](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html)

---

[← 33. Valutare un'applicazione LLM](../33-llm-evals/README.it.md) &nbsp;·&nbsp; [35. Reinforcement learning: imparare provando →](../../07-reinforcement-learning/35-rl-basics/README.it.md)
