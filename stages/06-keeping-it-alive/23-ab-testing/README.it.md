[ML Engineer from scratch](../../../README.it.md) / [Monitorare e migliorare](../README.it.md)

# A/B test per i modelli

Dimensione del campione, metriche di controllo e trappole statistiche.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/23-ab-testing/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ab-testing)

## A cosa serve

Un modello può migliorare tutte le metriche offline e non cambiare nulla per gli utenti, o addirittura peggiorare le cose. Solo un esperimento con assegnazione casuale separa l'effetto del modello da stagionalità, pubblicità e fortuna.

## Come funziona

Prima di iniziare scrivi quattro righe: ipotesi, metrica principale, effetto minimo che ti interessa e durata. Da qui ricavi la **dimensione del campione**: con una conversione di base `p` e un effetto assoluto `d` servono circa `16 · p(1-p) / d²` utenti per gruppo (significatività 5%, potenza 80%).

Durante il test:
- assegna le versioni per **utente** con un hash, così ognuno vede sempre la stessa;
- tieni sotto controllo le **guardrail metric**: latenza, reclami, ricavi;
- verifica che la proporzione tra i gruppi sia quella prevista. Se non lo è, c'è un errore nel test e i risultati non valgono.

Alla fine riporta un **intervallo di confidenza**, non solo un verdetto.

## Scriviamo il codice

Calcoliamo la dimensione del campione, analizziamo i risultati e simuliamo cosa succede se si sbircia il p-value ogni giorno.

```python
import hashlib, math
import numpy as np
rng = np.random.default_rng(0)

def assign(user, experiment, share=0.5):                 # stable, and independent across experiments
    h = int(hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:8], 16)
    return "B" if h / 2 ** 32 < share else "A"

def sample_size(p, d): return math.ceil(16 * p * (1 - p) / d ** 2)

def analyse(ca, na, cb, nb):
    pa, pb = ca / na, cb / nb
    pooled = (ca + cb) / (na + nb)
    z = (pb - pa) / math.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
    p = math.erfc(abs(z) / math.sqrt(2))
    half = 1.96 * math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    return pb - pa, half, p

n = sample_size(0.10, 0.01)
print(f"to detect 10% -> 11% you need {n} users per group; for 10% -> 10.5%, {sample_size(0.10, 0.005)}")

groups = [assign(u, "ranker-v2") for u in range(2 * n)]
na, nb = groups.count("A"), groups.count("B")
srm = math.erfc(abs(na - nb) / math.sqrt(na + nb) / math.sqrt(2))
print(f"split {na}/{nb}, sample ratio check p={srm:.2f} ({'ok' if srm > .001 else 'BROKEN'})")
d, half, p = analyse(rng.binomial(na, .10), na, rng.binomial(nb, .11), nb)
print(f"effect {d:+.2%} ± {half:.2%}, p={p:.4f}")

def false_alarm(peek, days=20, per_day=700, runs=2000):  # A and B are IDENTICAL here
    a = rng.binomial(per_day, .1, (runs, days)).cumsum(1); b = rng.binomial(per_day, .1, (runs, days)).cumsum(1)
    m = per_day * np.arange(1, days + 1); pool = (a + b) / (2 * m)
    z = np.abs(b - a) / m / np.sqrt(pool * (1 - pool) * 2 / m)
    return ((z > 1.96).any(1) if peek else z[:, -1] > 1.96).mean()
print(f"false alarms: one look {false_alarm(False):.0%}, looking daily {false_alarm(True):.0%}")
```

Guarda bene il risultato: l'effetto **c'è**, l'abbiamo inserito noi, eppure il p-value resta appena sopra 0,05. Con una potenza dell'80% succede una volta su cinque. "Non significativo" non vuol dire "nessun effetto", ed è per questo che si riporta l'intervallo.

Per eseguirlo: `python learn.py run 23`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
to detect 10% -> 11% you need 14401 users per group; for 10% -> 10.5%, 57601
split 14468/14334, sample ratio check p=0.43 (ok)
effect +0.71% ± 0.71%, p=0.0508
false alarms: one look 5%, looking daily 25%
```

## In produzione

Fai durare il test un numero intero di settimane, perché il lunedì non somiglia al sabato. Se hai bisogno di guardare spesso i risultati, usa metodi **sequenziali**, progettati apposta. Se il traffico è poco, scegli metriche più sensibili o tecniche come CUPED, che tolgono dal conto il comportamento precedente dell'utente. Per i sistemi di ranking c'è l'*interleaving*, che richiede molti meno utenti.

## Errori tipici

- **Venti metriche, una significativa.** Con una soglia del 5% è esattamente quello che ti aspetti dal caso.
- **Gruppi che si influenzano a vicenda.** In un marketplace le scorte vendute al gruppo B mancano al gruppo A. Dividi per città o per periodo.
- **Effetto novità.** I clic salgono perché c'è qualcosa di diverso, poi tornano come prima. Guarda l'andamento settimana per settimana.

## Esercizio: Stesso A/B test, metà degli utenti

Chi ha speso molto il mese scorso spenderà molto anche questo mese, con o senza la tua modifica. CUPED elimina questa parte prevedibile e restringe l'intervallo di confidenza a costo zero. Prima di fidarti del risultato, però, controlla che gli utenti siano stati divisi correttamente tra i due gruppi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 23
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Scrivi il piano completo di un A/B test per un modello che conosci. **Hai finito quando** il piano contiene campione, durata, regola di stop e cosa farai in ciascuno dei tre casi: meglio, peggio, incerto.

## Mettiti alla prova

**1. Vuoi rilevare un effetto grande la metà. Quanti utenti ti servono?**

- **A.** Circa 4 volte tanti
- **B.** Il doppio
- **C.** Gli stessi

<details>
<summary>Risposta</summary>

**A.** Il campione cresce con l'inverso del quadrato dell'effetto.

</details>

**2. Guardi il p-value ogni giorno e ti fermi appena scende sotto 0,05. Che cosa succede?**

- **A.** Niente, è corretto
- **B.** I falsi positivi aumentano ben oltre il 5%
- **C.** Il test diventa troppo severo

<details>
<summary>Risposta</summary>

**B.** Ogni volta che guardi dai al caso un'altra occasione per ingannarti.

</details>

## Per approfondire

- [Evan Miller: How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html)
- [Trustworthy Online Controlled Experiments](https://experimentguide.com/)

---

[← 22. Training-serving skew: quando offline e produzione non coincidono](../../05-from-model-to-system/22-training-serving-skew/README.it.md) &nbsp;·&nbsp; [24. Drift: quando i dati cambiano →](../24-drift-monitoring/README.it.md)
