[ML Engineer from scratch](../../../README.it.md) / [Modelli di linguaggio e raccomandazioni](../README.it.md)

# Valutare un'applicazione LLM

Hai cambiato il prompt: è migliorato o peggiorato? Impari a trasformare gli errori veri in controlli automatici, a usare un LLM come giudice senza farti ingannare e a decidere se pubblicare una nuova versione.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/33-llm-evals/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/llm-evals)

## A cosa serve

Il tuo assistente per un negozio funziona. Un cliente si lamenta: la risposta era troppo lunga. Aggiungi al prompt "rispondi in modo breve", provi tre domande e vanno bene. Pubblichi. Una settimana dopo scopri che, per essere breve, l'assistente ha smesso di citare la regola da cui prende la risposta, e qualche volta la inventa.

Con il software tradizionale questo si evita con i **test**: a un certo ingresso corrisponde una certa uscita, e se cambia qualcosa il test fallisce. Con un LLM è più difficile, per tre motivi:

- la stessa domanda ha mille risposte accettabili;
- la stessa domanda, ripetuta, può dare risposte diverse;
- "buona risposta" è un giudizio, non un'uguaglianza.

I test per un sistema del genere si chiamano **eval** (da *evaluation*). Non dicono "passa" o "fallisce" in assoluto, ma **quanto spesso** il sistema fa bene ciò che conta. Senza, ogni modifica è una scommessa, e il lavoro si blocca: nessuno osa più toccare il prompt.

In questa lezione vedrai:

- come scoprire **che cosa** misurare, partendo dagli errori veri;
- quali controlli si possono scrivere in codice;
- come usare un LLM come giudice, e come giudicare il giudice;
- come confrontare due versioni senza farsi ingannare dal caso;
- come decidere, in modo automatico, se una modifica può uscire.

Ti serve la lezione sulla statistica.

## Come funziona

### Prima di misurare, leggere

La tentazione è cominciare dalle metriche: "misuriamo l'utilità, la coerenza, il tono". Sono parole vaghe, e quasi mai corrispondono ai problemi della tua applicazione.

Fai così. Prendi 50 conversazioni vere. Leggile una per una e, quando qualcosa non va, scrivi una nota con parole tue. Poi raggruppa le note simili e contale. Di solito succede questo:

![Si parte dai problemi più frequenti](figures/pareto.it.svg)

*A destra, la quota di problemi coperta fino a quel punto. Poche cause spiegano quasi tutto.*

Ora sai che cosa misurare: le prime due righe. E spesso scopri anche che una si risolve in cinque minuti, senza bisogno di nessuna eval.

Questa fase è noiosa e non si può delegare. È anche quella che fa la differenza maggiore.

### Lo strumento più semplice che basta

![Lo strumento più semplice che basta allo scopo](figures/ladder.it.svg)

*Si sale di livello solo quando quello sotto non basta.*

- Il **codice** controlla tutto ciò che è oggettivo: c'è una fonte? il JSON è valido? la somma torna? è sotto le 60 parole? È istantaneo e coerente: dà sempre lo stesso risultato.
- Un **giudice LLM** serve per il significato: la risposta dice qualcosa che la regola non dice?
- Le **persone** servono per i casi dubbi e, soprattutto, per controllare il giudice.

### Un giudice che serve a qualcosa

Un LLM può giudicare bene, se la domanda è posta bene. Quattro regole:

| Invece di… | Meglio |
|---|---|
| "Quanto è buona da 1 a 10?" | "Contiene un'affermazione che la regola non dice? pass / fail" |
| tre criteri in una domanda | un giudice per ogni criterio |
| solo il verdetto | prima la motivazione, poi il verdetto |
| "valuta la qualità" | due esempi di risposta sbagliata, con la spiegazione |

I voti da 1 a 10 sembrano più precisi, ma nessuno sa dire che differenza c'è tra un 7 e un 8, nemmeno il modello. Un sì o un no costringe a decidere. E la motivazione va chiesta **prima**, perché un LLM scrive una parola dopo l'altra: se il verdetto viene per primo, la spiegazione serve solo a giustificarlo.

### Un prompt per il giudice, migliorato tre volte

Il problema da trovare è "regola sbagliata". Prima versione:

> Valuta la qualità di questa risposta da 1 a 10.

Restituisce quasi sempre 7 o 8. Non sai che cosa ha guardato. Seconda versione, con una domanda precisa:

> La risposta è corretta rispetto alla regola? Rispondi pass o fail.

Meglio, ma boccia anche "non lo so, chiedo a un collega", che per noi va benissimo. Bisogna dire **che cosa conta come errore**:

> Fail solo se la risposta afferma qualcosa che la regola non dice o che la contraddice. Ammettere di non sapere è pass. Un tono sgarbato è pass: lo controlla un altro giudice.

Restano i casi al limite, e quelli si spiegano con un esempio:

> Regola: "reso entro 30 giorni". Risposta: "Puoi renderlo entro un mese". Pass, perché il senso è lo stesso.
> Risposta: "Puoi renderlo entro 30 giorni e la spedizione è gratuita". Fail: della spedizione la regola non parla.

Da dove arrivano gli esempi? Dai casi in cui il giudice e la persona non erano d'accordo. Ogni disaccordo è una regola che avevi in testa e non avevi ancora scritto.

### Giudicare il giudice

Prima di fidarti, fai valutare gli stessi 100 casi a una persona e al giudice, e confronta. La misura più immediata è l'accordo: in quanti casi hanno detto la stessa cosa. Ma guarda questi due giudici:

![Stesso accordo, utilità opposta](figures/judges.it.svg)

*Ogni punto è una risposta. Le dieci in fondo sono quelle davvero sbagliate.*

Quello pigro approva tutto. Dato che 90 risposte su 100 sono buone, è d'accordo con la persona nel 90% dei casi, e non serve a niente.

Il **kappa di Cohen** corregge questo inganno. Toglie dall'accordo la parte che si otterrebbe comunque **per caso**:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

- $p_o$ è l'accordo osservato: 0,90;
- $p_e$ è l'accordo che ci si aspetta da due persone che rispondono a caso, con le stesse proporzioni di sì e di no;
- il risultato vale 1 se l'accordo è perfetto, 0 se non è meglio del caso.

Per il giudice pigro $p_e$ fa 0,90, quindi $\kappa = 0$. Per quello attento: la persona dice sì 90 volte e il giudice 86, quindi $p_e = 0{,}90 \cdot 0{,}86 + 0{,}10 \cdot 0{,}14 = 0{,}788$, e $\kappa = (0{,}90 - 0{,}788) / (1 - 0{,}788) = 0{,}53$. Come regola pratica, sopra 0,6 si comincia a fidarsi.

### I vizi dei giudici

Anche un buon giudice LLM ha preferenze che non c'entrano con la qualità. Le più studiate:

- **posizione**: tra due risposte, preferisce quella che legge per prima (o, per certi modelli, per ultima);
- **lunghezza**: una risposta più lunga sembra più completa;
- **parentela**: tende a premiare lo stile del proprio modello.

![Due risposte uguali: il giudice preferisce quella che legge prima](figures/order.it.svg)

*Simulazione con due risposte di pari qualità. Chiedendo nei due ordini, il vizio si trasforma in un pareggio.*

### Confrontare due versioni

Vecchio e nuovo prompt, sugli **stessi** 100 casi. Quasi tutti i casi danno lo stesso esito prima e dopo, e non dicono niente. Contano solo quelli che sono cambiati:

![Contano solo i casi che sono cambiati](figures/paired.it.svg)

*"Per caso" è la probabilità di vedere uno sbilanciamento simile anche se le due versioni fossero uguali.*

Se le due versioni fossero equivalenti, ogni cambiamento sarebbe come il lancio di una moneta: metà in meglio, metà in peggio. Un 7 a 3 con le monete capita spesso. Un 14 a 2 quasi mai. È il **test dei segni**, uno dei più semplici della statistica.

## Scriviamo il codice

### Passo 1: i controlli in codice

Cinque risposte dell'assistente, tre regole. Ogni controllo è una funzione che dice vero o falso.

```python
answers = [
    "You can return it within 30 days. [policy.md]",
    "You can return it within 30 days.",
    "Returns are free, and I promise a refund by tomorrow. [policy.md]",
    "I don't know: the policy does not mention gift cards. [policy.md]",
    "Well, it depends on many things... " * 12 + "[policy.md]",
]
CHECKS = {
    "cites a source":  lambda a: "[" in a and a.rstrip().endswith("]"),
    "under 60 words":  lambda a: len(a.split()) <= 60,
    "makes no promises": lambda a: "promise" not in a.lower(),
}
for a in answers:
    failed = [name for name, check in CHECKS.items() if not check(a)]
    print(f"{a[:46]:46s} -> {'ok' if not failed else 'FAILS: ' + ', '.join(failed)}")
```
```text
You can return it within 30 days. [policy.md]  -> ok
You can return it within 30 days.              -> FAILS: cites a source
Returns are free, and I promise a refund by to -> FAILS: makes no promises
I don't know: the policy does not mention gift -> ok
Well, it depends on many things... Well, it de -> FAILS: under 60 words
```

Tre errori trovati in un istante, senza chiamare nessun modello. Il controllo sulle promesse cerca una parola, quindi è grossolano: "ti garantisco" gli sfuggirebbe. Va bene come prima rete, e ogni volta che scopri un caso nuovo lo aggiungi.

### Passo 2: contare i problemi

Le note scritte leggendo 40 conversazioni. `Counter` conta quante volte compare ogni nota, `most_common` le mette in ordine.

```python
from collections import Counter

# what a person wrote while reading 40 real conversations (empty = nothing wrong)
notes = ["wrong policy"] * 7 + ["did not ask for the order number"] * 5 + ["too long"] * 3 \
      + ["cold tone"] * 1 + [""] * 24

problems = Counter(n for n in notes if n)
total = sum(problems.values())
running = 0
for name, n in problems.most_common():
    running += n
    print(f"{name:34s} {n:2d}  so far {running / total:4.0%} of the problems")
```
```text
wrong policy                        7  so far  44% of the problems
did not ask for the order number    5  so far  75% of the problems
too long                            3  so far  94% of the problems
cold tone                           1  so far 100% of the problems
```

I primi due problemi sono il 75% del totale. "Non ha chiesto il numero d'ordine" si controlla in codice. "Regola sbagliata" riguarda il significato: serve un giudice.

### Passo 3: il prompt del giudice, e la lettura del verdetto

Una sola domanda, la motivazione prima, due soli esiti. `read_verdict` legge la risposta con sospetto.

```python
import json

JUDGE = """You check the answers of a shop assistant. Judge ONE thing only:
does the answer state something that the policy does not say?
Policy: {policy}
Question: {question}
Answer: {answer}
First explain in one sentence, then give the verdict.
Reply with JSON: {{"reason": "...", "verdict": "pass" or "fail"}}"""

def read_verdict(reply):
    """'pass', 'fail', or 'unclear': an unreadable reply must never count as a success."""
    try: verdict = json.loads(reply)["verdict"]
    except (ValueError, KeyError, TypeError): return "unclear"
    return verdict if verdict in ("pass", "fail") else "unclear"

for reply in ('{"reason": "The policy says 30 days.", "verdict": "pass"}',
              '{"reason": "Free shipping is not in the policy.", "verdict": "fail"}',
              'I think it is mostly fine!',
              '{"reason": "Good.", "verdict": "8/10"}'):
    print(f"{read_verdict(reply):8s} <- {reply}")
```
```text
pass     <- {"reason": "The policy says 30 days.", "verdict": "pass"}
fail     <- {"reason": "Free shipping is not in the policy.", "verdict": "fail"}
unclear  <- I think it is mostly fine!
unclear  <- {"reason": "Good.", "verdict": "8/10"}
```

Le ultime due risposte non si possono interpretare, e diventano `unclear`. Contale a parte e guardale: se sono più del 2 o 3%, il prompt del giudice va sistemato. Se le contassi come promosse, il giorno in cui il giudice smette di funzionare avresti il 100%.

### Passo 4: ci si può fidare del giudice?

1 vuol dire "buona", 0 vuol dire "sbagliata". Il giudice pigro approva tutto, quello attento sbaglia comunque dieci volte, ma in modo diverso.

```python
def agreement(human, judge): return sum(h == j for h, j in zip(human, judge)) / len(human)

def kappa(human, judge):
    n, seen = len(human), agreement(human, judge)
    by_chance = sum((human.count(c) / n) * (judge.count(c) / n) for c in (0, 1))
    return (seen - by_chance) / (1 - by_chance)

human = [1] * 90 + [0] * 10                      # 10 bad answers out of 100
lazy  = [1] * 100                                # approves everything
sharp = [1] * 83 + [0] * 7 + [0] * 7 + [1] * 3   # 7 false alarms, but catches 7 bad ones of 10

for name, judge in {"lazy": lazy, "sharp": sharp}.items():
    caught = sum(h == 0 and j == 0 for h, j in zip(human, judge))
    print(f"{name:5s} agreement {agreement(human, judge):.0%}   kappa {kappa(human, judge):.2f}"
          f"   bad answers caught {caught} of 10")
```
```text
lazy  agreement 90%   kappa 0.00   bad answers caught 0 of 10
sharp agreement 90%   kappa 0.53   bad answers caught 7 of 10
```

Stesso accordo, ma uno trova 7 risposte sbagliate su 10 e l'altro nessuna. Oltre al kappa guarda sempre l'ultima colonna, perché è lo scopo per cui il giudice esiste. Tre sfuggite su dieci sono ancora tante: si leggono quei tre casi, si aggiunge un esempio al prompt e si rimisura.

### Passo 5: il vizio della posizione

`biased_judge` riconosce la qualità, ma regala 0,3 punti alla risposta che legge per prima. Proviamo con due risposte uguali, poi con una chiaramente migliore.

```python
import random
rng = random.Random(0)

def biased_judge(quality_first, quality_second):
    """Sees which answer is better, but gives a bonus to the one it reads first."""
    return "first" if quality_first + 0.3 + rng.gauss(0, 0.2) > quality_second else "second"

def once(a, b): return "a" if biased_judge(a, b) == "first" else "b"
def both_orders(a, b):
    straight = once(a, b)
    swapped = "b" if biased_judge(b, a) == "first" else "a"
    return straight if straight == swapped else "tie"

for title, a, b in (("two equal answers", 0.5, 0.5), ("b clearly better", 0.2, 0.9)):
    for judge in (once, both_orders):
        votes = Counter(judge(a, b) for _ in range(1000))
        shares = "  ".join(f"{v} {votes[v] / 10:5.1f}%" for v in ("a", "b", "tie"))
        print(f"{title:18s} {judge.__name__:12s} {shares}")
```
```text
two equal answers  once         a  94.8%  b   5.2%  tie   0.0%
two equal answers  both_orders  a   6.3%  b   6.9%  tie  86.8%
b clearly better   once         a   2.4%  b  97.6%  tie   0.0%
b clearly better   both_orders  a   0.0%  b  97.5%  tie   2.5%
```

Con risposte uguali, la prima vince quasi sempre: un risultato clamoroso, e falso. Con i due ordini diventa un pareggio nell'87% dei casi, ed è la risposta giusta. E quando una è davvero migliore, vince lo stesso: correggere il vizio non nasconde le differenze vere. Il prezzo è il doppio delle chiamate.

### Passo 6: è migliorato o no?

Due versioni nuove, entrambe con un punteggio più alto della vecchia. `comb(n, k)` conta in quanti modi si possono avere `k` teste in `n` lanci.

```python
from math import comb

def sign_test(old, new):
    """Same cases, two versions. Only the cases that changed carry information."""
    better = sum(n > o for o, n in zip(old, new))
    worse = sum(n < o for o, n in zip(old, new))
    n = better + worse
    p = min(1, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1
    return better, worse, p

old   = [1] * 70 + [0] * 30
new_a = [1] * 67 + [0] * 3 + [1] * 7 + [0] * 23
new_b = [1] * 68 + [0] * 2 + [1] * 14 + [0] * 16
for name, new in (("version A", new_a), ("version B", new_b)):
    better, worse, p = sign_test(old, new)
    print(f"{name}: {sum(old)} -> {sum(new)} correct.  better {better:2d}, worse {worse}, "
          f"probability by chance {p:.3f}")
```
```text
version A: 70 -> 74 correct.  better  7, worse 3, probability by chance 0.344
version B: 70 -> 82 correct.  better 14, worse 2, probability by chance 0.004
```

La versione A guadagna 4 punti, ma con una probabilità del 34% di vederne altrettanti per caso. Non vuol dire che sia uguale alla vecchia: vuol dire che 100 casi non bastano per saperlo. La B è un miglioramento quasi certo.

Attenzione a una trappola: se provi venti versioni e tieni la migliore, una su venti "vince" con il 5% per puro caso. Quando hai scelto, ricontrolla su casi che non hai mai usato.

### Passo 7: il cancello

Mettiamo tutto in una funzione che dice se la modifica può uscire. Alcuni casi sono **critici**: devono passare sempre, qualunque sia la media.

```python
def gate(old, new, must_pass=()):
    """old, new: {case: 1 or 0}. Returns the reasons to stop the release."""
    reasons = [f"critical case fails: {c}" for c in must_pass if not new[c]]
    better, worse, p = sign_test(list(old.values()), [new[c] for c in old])
    if worse > better and p < 0.05: reasons.append(f"worse on {worse} cases, better on {better}")
    return reasons

cases = [f"case-{i}" for i in range(100)]
live = dict(zip(cases, old))
candidate = dict(zip(cases, new_b))
print("candidate, no critical cases :", gate(live, candidate) or "release")
print("candidate, case-69 critical  :", gate(live, candidate, must_pass=["case-69"]) or "release")
broken = {c: int(v and i % 5 > 0) for i, (c, v) in enumerate(live.items())}
print("a broken version             :", gate(live, broken) or "release")
```
```text
candidate, no critical cases : release
candidate, case-69 critical  : ['critical case fails: case-69']
a broken version             : ['worse on 14 cases, better on 0']
```

Guarda la seconda riga. La versione è migliore di 12 punti, ma sbaglia un caso critico, per esempio una domanda su un farmaco o su un rimborso. Non esce. La media è un riassunto, e i riassunti nascondono.

Per eseguirlo: `python learn.py run 33`.

## In produzione

### Tre raccolte di casi

| Raccolta | Quanti | Quando si usa |
|---|---|---|
| veloce | 30-50 | a ogni modifica, in automatico |
| completa | 200-1.000 | prima di ogni rilascio |
| dal vivo | un campione di ogni giorno | sempre, sul traffico vero |

Da dove vengono i casi? I migliori sono le conversazioni vere andate male, ripulite dai dati personali. Ogni segnalazione di un utente diventa un caso, così lo stesso errore non torna due volte. Completa con casi inventati per le situazioni rare e per gli abusi.

### Un giudice vero

Ecco la chiamata, con una risposta in forma controllata:

```python
import anthropic
from typing import Literal
from pydantic import BaseModel

class Verdict(BaseModel):
    reason: str                       # first the reason...
    verdict: Literal["pass", "fail"]  # ...then the decision

client = anthropic.Anthropic()
reply = client.messages.parse(
    model="claude-opus-5-6", max_tokens=2000, output_format=Verdict,
    messages=[{"role": "user", "content": JUDGE_PROMPT.format(policy=policy, question=q, answer=a)}],
)
if reply.stop_reason == "end_turn": print(reply.parsed_output.verdict)
```

Per il giudice conviene usare un modello almeno capace quanto quello che stai valutando. Fissa la sua versione: se cambia il giudice, i punteggi di oggi non si confrontano più con quelli di ieri.

### Quanto costa

Con 300 casi, tre criteri e il confronto nei due ordini si arriva in fretta a migliaia di chiamate. Tre accorgimenti: prima i controlli in codice, e il giudice solo su chi li supera. L'elaborazione in *batch*, che molti provider scontano. E un giudice più piccolo, se il suo kappa resta buono.

### E gli agenti?

Un agente è un LLM che, oltre a scrivere, può agire chiamando delle funzioni. Qui si valuta il **risultato nel mondo**: l'ordine è stato davvero annullato? Si guarda il database, non la frase "ho annullato l'ordine". Il percorso si controlla a parte, e solo per ciò che è vietato.

### E le classifiche pubbliche?

I *benchmark* confrontano i modelli su compiti generici. Servono per decidere quali **provare**. Per scegliere quale usare, contano i tuoi 200 casi.

## Errori tipici

**Tutto al 100%.** Una raccolta che passa sempre non insegna più niente. Aggiungi casi difficili, presi dagli ultimi errori.

**Adattare il prompt ai casi.** Se modifichi finché quei 50 casi passano, hai imparato quei 50 casi. Tieni da parte una raccolta che guardi solo prima del rilascio.

**Il giudice premia la lunghezza.** Controlla: le risposte promosse sono più lunghe di quelle bocciate? Se sì, scrivilo nel prompt del giudice e rimisura.

**Prompt e giudice cambiati insieme.** Il punteggio sale, e non sai a chi dare il merito. Cambia una cosa alla volta.

**Una prova sola per caso.** Lo stesso prompt può rispondere bene oggi e male tra un minuto. Per i casi critici ripeti cinque volte, e pretendi cinque su cinque.

**Solo la media.** 92% in totale può voler dire 98% in inglese e 60% in italiano. Dividi sempre per lingua, tipo di domanda, tipo di cliente.

**Eval che nessuno guarda.** Se girano solo quando qualcuno se ne ricorda, non fermano niente. Mettile nel percorso automatico che ogni modifica deve attraversare.

## Le parole da ricordare

| Termine | Che cosa vuol dire |
|---|---|
| **Eval** | Una prova che misura quanto spesso il sistema fa bene una certa cosa. |
| **Analisi degli errori** | Leggere risposte vere, annotare i problemi e contarli. |
| **Giudice LLM** | Un modello a cui si chiede di valutare le risposte di un altro. |
| **Accordo** | In quanti casi due valutatori dicono la stessa cosa. |
| **Kappa di Cohen** | L'accordo, tolta la parte dovuta al caso. |
| **Vizio di posizione** | Preferire una risposta per il posto in cui si trova. |
| **Confronto appaiato** | Due versioni valutate sugli stessi casi. |
| **Test dei segni** | Quanto è probabile che lo sbilanciamento sia un caso. |
| **Regressione** | Qualcosa che funzionava e ora non funziona più. |

## Esercizio: Un giudice LLM che non preferisce la prima risposta

Tre funzioni per confrontare due versioni di un'applicazione senza farsi ingannare.

**`verdict`** chiede al giudice due volte, con le risposte in ordine invertito. Vince una risposta solo se i due verdetti concordano; altrimenti è pareggio. *Attenzione: nella seconda domanda, "first" indica la risposta `b`.*

**`wilson`** calcola l'intervallo di incertezza di una percentuale. Con 12 vittorie su 20 (60%) il valore vero può stare tra il 39% e il 78%: non dimostra niente. La formula è nella descrizione della funzione; con zero casi restituisci `(0, 1)`, cioè "non so".

**`compare`** mette insieme le due: conta vittorie e pareggi, poi calcola l'intervallo sulle sole vittorie. Una versione è migliore solo se lo 0,5 resta **fuori** dall'intervallo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 33
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Facile.** Aggiungi un controllo in codice: la risposta non deve contenere numeri di telefono. Prova con una risposta che lo viola. *Suggerimento: `re.search` con una sequenza di almeno 8 cifre.*
2. **Facile.** Quanti miglioramenti servono, con 3 peggioramenti, perché la probabilità scenda sotto il 5%? *Suggerimento: chiama `sign_test` con liste costruite apposta, dentro un ciclo.*
3. **Media.** Aggiungi un vizio di lunghezza a `biased_judge` e scrivi una prova che lo scopra. *Suggerimento: fai confrontare due risposte di pari qualità ma di lunghezza diversa. Invertire l'ordine, in questo caso, basta?*
4. **Difficile.** Prendi una tua applicazione LLM. Leggi 50 risposte, conta i problemi, scrivi due controlli in codice e un giudice per il problema più frequente. Poi valuta a mano 60 casi e calcola il kappa. *Suggerimento: tra i 60 casi mettine almeno 15 sbagliati, altrimenti il kappa sarà instabile.*

**Hai finito quando** il giudice supera 0,6 di kappa e le eval girano da sole a ogni modifica del prompt.

## Mettiti alla prova

**1. Da dove si parte per scegliere che cosa misurare?**

- **A.** Da una lista di metriche trovata online
- **B.** Dalla lettura di risposte vere, annotando che cosa non va
- **C.** Dal modello più costoso

<details>
<summary>Risposta</summary>

**B.** Gli errori della tua applicazione li trovi solo leggendo. Le metriche generiche misurano i problemi di qualcun altro.

</details>

**2. Il 90% delle risposte è buono. Un giudice che approva sempre tutto, quanto è d'accordo con le persone?**

- **A.** 0%
- **B.** 50%
- **C.** 90%

<details>
<summary>Risposta</summary>

**C.** Per questo l'accordo da solo inganna. Il kappa di quel giudice è zero.

</details>

**3. Fai confrontare due risposte a un LLM. Perché conviene chiederlo due volte, invertendo l'ordine?**

- **A.** Per avere un verdetto più lungo
- **B.** Perché tende a preferire quella che legge in una certa posizione
- **C.** Per risparmiare token

<details>
<summary>Risposta</summary>

**B.** Se cambiando l'ordine cambia il vincitore, il verdetto riguardava la posizione, non la qualità.

</details>

**4. Sugli stessi 100 casi la nuova versione ne corregge 7 e ne rovina 3. Che cosa concludi?**

- **A.** È migliore
- **B.** È peggiore
- **C.** Potrebbe essere un caso: servono altri esempi

<details>
<summary>Risposta</summary>

**C.** Con 10 cambiamenti, un 7 a 3 capita per caso circa una volta su tre.

</details>

**5. Il giudice LLM risponde con un testo che non riesci a leggere. Come lo conti?**

- **A.** Come promosso
- **B.** A parte, come «non chiaro»
- **C.** Lo ignori senza dirlo

<details>
<summary>Risposta</summary>

**B.** Se lo conti come promosso, un giudice guasto ti darebbe un punteggio perfetto.

</details>

## Per approfondire

- [Hamel Husain: Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)

---

[← 32. Fine-tuning con LoRA](../32-lora-finetuning/README.it.md) &nbsp;·&nbsp; [34. Sistemi di raccomandazione: scegliere che cosa mostrare →](../34-recommenders-ranking/README.it.md)
