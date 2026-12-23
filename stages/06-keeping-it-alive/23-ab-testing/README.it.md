[ML Engineer from scratch](../../../README.it.md) / [Tenerlo vivo](../README.it.md)

# A/B test per modelli

Dimensione del campione, metriche guardiano e trappole statistiche.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/23-ab-testing/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ab-testing)

## Perché ti serve

Un modello può migliorare ogni metrica offline e non cambiare nulla per gli utenti, o peggiorare le cose. Solo un esperimento con assegnazione casuale separa l'effetto del modello da stagione, pubblicità e fortuna.

## Come funziona

Prima di iniziare scrivi quattro righe: ipotesi, metrica principale, effetto minimo che ti interessa, durata. Da qui ricavi il **campione**: per una conversione base `p` e un effetto assoluto `d`, circa `16 · p(1-p) / d²` utenti per gruppo (significatività 5%, potenza 80%).

Durante il test:
- assegna per **utente** con un hash, così ognuno vede sempre la stessa versione;
- controlla le **metriche guardiano**: latenza, reclami, ricavi;
- verifica che la proporzione tra i gruppi sia quella prevista. Se non lo è, il test è rotto e i risultati non valgono.

Alla fine riporta un **intervallo**, non solo un verdetto.

## Costruiscilo

Calcolo del campione, analisi, e una simulazione che mostra il danno di sbirciare ogni giorno.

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

Guarda bene il risultato: l'effetto **esiste** (lo abbiamo inserito noi) eppure il p-value resta appena sopra 0,05. Con una potenza dell'80% succede una volta su cinque. "Non significativo" non vuol dire "nessun effetto": per questo si riporta l'intervallo.

Eseguilo: `python learn.py run 23`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
to detect 10% -> 11% you need 14401 users per group; for 10% -> 10.5%, 57601
split 14468/14334, sample ratio check p=0.43 (ok)
effect +0.71% ± 0.71%, p=0.0508
false alarms: one look 5%, looking daily 25%
```

## In produzione

Fai durare il test settimane intere: il lunedì non somiglia al sabato. Se hai bisogno di guardare spesso, usa metodi **sequenziali** progettati per questo. Con poco traffico preferisci metriche più sensibili o tecniche come CUPED, che sottraggono il comportamento precedente dell'utente. Per i sistemi di ranking l'*interleaving* richiede molti meno utenti.

## Dove si rompe

- **Venti metriche, una significativa.** Al 5% è proprio ciò che ti aspetti dal caso.
- **Gruppi che si influenzano.** In un marketplace le scorte vendute a B mancano ad A. Dividi per città o per periodo.
- **Effetto novità.** I clic salgono perché è diverso, poi tornano come prima. Guarda l'andamento settimana per settimana.

## Esercizio: Stesso test, metà degli utenti

Chi ha speso molto il mese scorso spenderà molto anche questo, con o senza la tua modifica. CUPED toglie quella parte prevedibile e restringe l'intervallo gratis. Prima di fidarti di un risultato, però, controlla che la divisione stessa non sia guasta.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 23
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Scrivi il piano completo di un A/B test per un modello che conosci. **È fatto quando** contiene campione, durata, regola di arresto e cosa farai in ciascuno dei tre esiti: meglio, peggio, incerto.

## Controlla di aver capito

**1. Vuoi rilevare un effetto grande la metà. Quanti utenti in più servono?**

- **A.** Circa 4 volte tanti
- **B.** Il doppio
- **C.** Gli stessi

<details>
<summary>Risposta</summary>

**A.** Il campione cresce con l'inverso del quadrato dell'effetto.

</details>

**2. Guardi il p-value ogni giorno e ti fermi appena scende sotto 0,05. Cosa succede?**

- **A.** Nulla, è corretto
- **B.** I falsi positivi aumentano molto oltre il 5%
- **C.** Il test diventa troppo severo

<details>
<summary>Risposta</summary>

**B.** Ogni sguardo è un'altra occasione per essere ingannati dal caso.

</details>

## Per approfondire

- [Evan Miller: How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html)
- [Trustworthy Online Controlled Experiments](https://experimentguide.com/)

---

[← 22. Lo scarto tra training e produzione](../../05-from-model-to-system/22-training-serving-skew/README.it.md) &nbsp;·&nbsp; [24. Drift: accorgersi che il mondo è cambiato →](../24-drift-monitoring/README.it.md)
