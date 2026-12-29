[ML Engineer from scratch](../../../README.it.md) / [Modelli di linguaggio e raccomandazioni](../README.it.md)

# Fine-tuning con LoRA

Insegnare un comportamento nuovo a un modello già addestrato, modificando meno dell'1% dei suoi numeri. Costruisci LoRA da zero, lo confronti con il fine-tuning completo e capisci quando non serve.

[English](README.md) · Italiano &nbsp;|&nbsp; 105 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/34-lora-finetuning/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/lora-finetuning)

## A cosa serve

Un'azienda classifica le richieste dei clienti in 40 categorie, con regole interne che nessuno al di fuori conosce. Il prompt è arrivato a sei pagine. Funziona abbastanza bene, ma ogni richiesta paga sei pagine di istruzioni, e su certe categorie il modello continua a sbagliare.

Hanno però 5.000 richieste già classificate da persone. Invece di **spiegare** le regole a parole, si può mostrarle al modello e lasciare che le impari dagli esempi. È il **fine-tuning**: si prende un modello già addestrato e si continua il training per poco, con dati propri.

Il problema è la dimensione. Un modello da 8 miliardi di pesi, per un training completo, chiede quasi 100 GB di memoria. **LoRA** è l'idea che ha reso il fine-tuning accessibile: i pesi originali restano fermi, e si impara soltanto una piccola **correzione**. Il risultato è un file di qualche decina di megabyte, che si può accendere e spegnere.

In questa lezione vedrai:

- quando il fine-tuning serve davvero, e quando è la risposta sbagliata;
- perché una correzione può essere descritta con pochissimi numeri;
- come costruire LoRA in quindici righe;
- quanto rende con pochi esempi, e che cosa fa dimenticare;
- come si preparano i dati, che è la parte che conta di più.

Ti servono le lezioni sulle matrici e sulla rete neurale, e sapere com'è fatto un transformer.

## Come funziona

### Serve davvero?

Il fine-tuning è spesso la prima idea che viene in mente. Dovrebbe essere la terza.

| Il problema | Che cosa provare |
|---|---|
| non segue bene le istruzioni | un prompt più chiaro, qualche esempio |
| non conosce i tuoi documenti o i dati di oggi | RAG (cercare i documenti giusti e darli al modello con la domanda), oppure un tool, cioè una funzione che il modello può chiamare |
| deve sempre usare un certo formato | output strutturati: uno schema che la risposta è obbligata a seguire |
| serve un comportamento difficile da spiegare a parole, e hai centinaia di esempi | **fine-tuning** |
| un modello grande lo fa bene, ma costa troppo | **fine-tuning** di uno piccolo, con le risposte del grande (se la licenza lo permette) |

La regola da ricordare: il fine-tuning insegna **come comportarsi**, non **che cosa è vero**. Se gli insegni i prezzi del listino, il mese prossimo saranno sbagliati e dovrai rifare tutto.

### L'idea: imparare la differenza

In un layer c'è una grande matrice di pesi $W$. Il fine-tuning completo la modifica tutta. LoRA la lascia com'è e aggiunge una correzione:

$$
W' = W + \frac{\alpha}{r} \, B A
$$

- $W$ è la matrice originale, **congelata**: non cambia mai;
- $A$ ha $r$ righe e tante colonne quanti sono i valori in ingresso;
- $B$ ha tante righe quanti sono i valori in uscita e $r$ colonne;
- $r$ è il **rango**, un numero piccolo che scegli tu, per esempio 8;
- $\alpha$ regola quanto pesa la correzione.

Moltiplicando una matrice alta e stretta per una bassa e larga se ne ottiene una grande:

![Due matrici sottili al posto di una grande](figures/lowrank.it.svg)

*Il disegno non è in scala: con rango 8 e lato 4.096 le strisce sarebbero invisibili.*

Quanti numeri si imparano? Con ingresso e uscita di lato $d$:

$$
\text{completo: } d^2 \qquad \text{LoRA: } 2\,d\,r
$$

Con $d = 4096$ e $r = 8$: 16.777.216 contro 65.536. **Lo 0,4%.**

### Perché bastano così pochi numeri?

Una matrice prodotta così non può essere qualunque: è costretta a essere "semplice". Il rango misura in quante **direzioni indipendenti** una matrice può agire. Un esempio: "rendi tutto più formale" è una sola direzione, anche se tocca milioni di pesi. La scommessa di LoRA è che adattare un modello a un compito richieda poche direzioni di questo tipo, perché quasi tutto ciò che serve il modello lo sa già. In pratica funziona sorprendentemente bene, purché il compito nuovo non sia troppo lontano da ciò che conosce.

### Partire da zero, letteralmente

![L'originale resta, la correzione si aggiunge](figures/paths.it.svg)

*L'ingresso percorre due strade, e i risultati si sommano.*

All'inizio $A$ contiene numeri casuali e $B$ tutti zeri. Il prodotto è zero, quindi al primo passo il modello risponde **esattamente** come l'originale. Da lì il training si allontana quanto basta.

Perché non mettere a zero tutte e due? Perché il gradiente di $B$ dipende da $A$ e quello di $A$ dipende da $B$: con due zeri, nessuna delle due imparerebbe mai.

### Che cosa deve imparare

Nel training di un LLM il modello predice ogni token a partire dai precedenti. Ma non vogliamo che impari a scrivere le domande dei clienti. Quindi la loss si calcola solo sulla **risposta**:

![La loss guarda soltanto la risposta](figures/mask.it.svg)

*Anche il segnale di fine va imparato, altrimenti il modello non smette più di scrivere.*

### Congelato e compresso: QLoRA

Se i pesi originali non cambiano, serve solo leggerli. Allora si possono tenere in una forma compressa a 4 bit, che vedrai nella lezione sulla quantizzazione, e addestrare la correzione in precisione normale. Si chiama **QLoRA**, e permette di adattare un modello da 8 miliardi di pesi con una scheda grafica da casa.

## Scriviamo il codice

### Passo 1: contare i numeri

```python
def full(d_in, d_out): return d_in * d_out
def low_rank(d_in, d_out, r): return r * (d_in + d_out)

d = 4096
print(f"the whole matrix: {full(d, d):>11,} numbers")
for r in (4, 8, 16, 64):
    print(f"rank {r:2d}: {low_rank(d, d, r):>11,} numbers, {low_rank(d, d, r) / full(d, d):6.2%}")
```
```text
the whole matrix:  16,777,216 numbers
rank  4:      32,768 numbers,  0.20%
rank  8:      65,536 numbers,  0.39%
rank 16:     131,072 numbers,  0.78%
rank 64:     524,288 numbers,  3.12%
```

Anche con rango 64, che è già alto, si resta al 3%.

### Passo 2: vedere che cos'è il rango

Prima, un prodotto piccolo: 4 numeri per 4 numeri ne danno 16. Guarda le righe: sono tutte **multipli** della prima. È la prova che si tratta di una sola direzione.

Poi una misura. La funzione `svd` scompone una matrice nelle sue direzioni, dalla più importante alla meno importante. Ne teniamo solo `r` e guardiamo quanto si perde.

```python
import torch
torch.manual_seed(0)

B = torch.tensor([[1.], [2.], [0.], [-1.]])      # 4 rows, 1 column
A = torch.tensor([[3., 0., 1., 2.]])             # 1 row, 4 columns
print("8 numbers become 16:\n", B @ A)

def left_over(M, r):
    """How much of M is lost if we keep only its r most important directions."""
    U, S, V = torch.linalg.svd(M)
    return ((M - U[:, :r] * S[:r] @ V[:r]).norm() / M.norm()).item()

noise = torch.randn(64, 64)
simple = torch.randn(64, 3) @ torch.randn(3, 64) + 0.05 * noise     # 3 real directions, plus noise
for name, M in (("random matrix", noise), ("simple change", simple)):
    lost = " ".join(f"{left_over(M, r):4.0%}" for r in (1, 3, 8))
    print(f"{name}: lost with rank 1, 3, 8: {lost}")
```
```text
8 numbers become 16:
 tensor([[ 3.,  0.,  1.,  2.],
        [ 6.,  0.,  2.,  4.],
        [ 0.,  0.,  0.,  0.],
        [-3., -0., -1., -2.]])
random matrix: lost with rank 1, 3, 8:  97%  92%  79%
simple change: lost with rank 1, 3, 8:  78%   3%   2%
```

La matrice casuale non si può riassumere: con 8 direzioni si perde ancora il 79%. L'altra è nata da 3 direzioni più un po' di rumore, e con 3 si conserva quasi tutto. LoRA funziona se la correzione che serve somiglia alla seconda.

### Passo 3: il layer LoRA

`LoRALinear` avvolge un layer esistente. `requires_grad = False` dice a PyTorch di non calcolare gradienti per quei pesi: è il congelamento.

```python
import copy
from torch import nn

class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad = False          # frozen
        self.A = nn.Parameter(torch.randn(r, base.in_features) / r ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # zero: no effect at the start
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

def add_lora(model, r=4):
    model = copy.deepcopy(model)
    for i, layer in enumerate(model):
        if isinstance(layer, nn.Linear): model[i] = LoRALinear(layer, r)
    return model

def network():
    return nn.Sequential(nn.Linear(16, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                         nn.Linear(128, 1))

base = network()
lora = add_lora(base)
x = torch.randn(5, 16)
count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
print("same answers before training:", torch.allclose(base(x), lora(x)))
print(f"numbers to train: {count(base):,} -> {count(lora):,}")
```
```text
same answers before training: True
numbers to train: 18,817 -> 2,116
```

Le risposte sono identiche, come previsto, e i numeri da addestrare scendono da 18.817 a 2.116. In una rete così piccola è ancora l'11%: il risparmio cresce con la dimensione delle matrici.

### Passo 4: la prova, con pochi esempi

La rete impara prima un compito con 4.000 esempi. Poi arriva un compito nuovo, simile ma spostato, con soli **150** esempi. Confrontiamo quattro scelte, su 2.000 casi mai visti.

```python
def fit(model, X, y, steps=1500, lr=3e-3):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

def error(model, X, y):
    with torch.no_grad(): return nn.functional.mse_loss(model(X), y).item()

w = torch.randn(16, 1); w = 1.5 * w / w.norm()
old_task = lambda X: torch.sin(X @ w)
new_task = lambda X: torch.sin(X @ w + 0.8 * X[:, :1])               # similar, but shifted
X_big, X_small, X_test = torch.randn(4000, 16), torch.randn(150, 16), torch.randn(2000, 16)

fit(base, X_big, old_task(X_big))                                    # a lot of data, once
scratch = fit(network(), X_small, new_task(X_small), 400)
tuned = fit(copy.deepcopy(base), X_small, new_task(X_small), 400)
lora  = fit(add_lora(base), X_small, new_task(X_small), 400)
print("error on 2,000 unseen examples        new task   old task   trained numbers")
for name, m in (("base, untouched", base), ("new network, 150 examples", scratch),
                ("full fine-tuning, 150 examples", tuned), ("LoRA, 150 examples", lora)):
    new, old = error(m, X_test, new_task(X_test)), error(m, X_test, old_task(X_test))
    print(f"{name:36s} {new:8.3f}   {old:8.3f}   {count(m) if m is not base else 0:8,}")
```
```text
error on 2,000 unseen examples        new task   old task   trained numbers
base, untouched                         0.282      0.001          0
new network, 150 examples               0.378      0.373     18,817
full fine-tuning, 150 examples          0.039      0.217     18,817
LoRA, 150 examples                      0.023      0.230      2,116
```

![Con pochi esempi conviene partire da ciò che il modello sa già](figures/results.it.svg)

*Con 150 esempi, imparare da zero va peggio che non fare niente.*

Tre cose da notare:

- La **rete nuova** fallisce: 150 esempi non bastano per imparare tutto. Le altre partono da ciò che la base sapeva già.
- **LoRA fa meglio del fine-tuning completo**, con nove volte meno numeri. Con pochi dati, avere meno libertà aiuta: è più difficile imparare a memoria. Con molti dati il vantaggio di solito sparisce o si inverte.
- Guarda la colonna del **vecchio compito**: l'errore passa da 0,001 a oltre 0,2, in entrambi i casi. La rete ha **dimenticato**. LoRA non protegge da questo.

### Passo 5: fondere, o spegnere

La correzione si può sommare ai pesi una volta per tutte: stesse risposte, nessun calcolo in più. Oppure si tiene separata, e allora basta azzerare la scala per tornare all'originale.

```python
def merge(model):
    """Add the correction to the weights: same answers, no extra work at each call."""
    out = copy.deepcopy(model)
    for i, layer in enumerate(out):
        if isinstance(layer, LoRALinear):
            layer.base.weight.data += layer.scale * layer.B.data @ layer.A.data
            out[i] = layer.base
    return out

merged = merge(lora)
with torch.no_grad():
    print("largest difference after merging:", f"{(merged(X_test) - lora(X_test)).abs().max():.6f}")
    for layer in lora:
        if isinstance(layer, LoRALinear): layer.scale = 0            # switch the adapter off
    print("adapter off = original model:   ", torch.equal(lora(X_test), base(X_test)))
```
```text
largest difference after merging: 0.000001
adapter off = original model:    True
```

Ecco il vantaggio vero di LoRA rispetto alla dimenticanza: il modello di partenza è ancora lì, intatto. Con un solo modello in memoria puoi tenere dieci correzioni diverse, una per ogni cliente o per ogni compito, e scegliere quale applicare a ogni richiesta.

### Passo 6: mascherare la domanda

Per ogni token c'è un'etichetta, cioè quello che il modello dovrebbe scrivere. Sui token della domanda mettiamo `-100`, il valore che la loss di PyTorch salta.

```python
IGNORE = -100                                    # the value that PyTorch's loss skips
prompt = ["<user>", "Where", "is", "8812", "?", "<assistant>"]
answer = ["Shipped", "on", "3", "May", "<end>"]
tokens = prompt + answer
labels = [IGNORE] * len(prompt) + answer
print("token      ", " ".join(f"{t:>11s}" for t in tokens[4:]))
print("to predict ", " ".join(f"{'-' if t == IGNORE else t:>11s}" for t in labels[4:]))

scores = torch.zeros(4, 10); scores[0, 1] = scores[1, 2] = 5.0       # right on 2 tokens out of 4
target = torch.tensor([IGNORE, IGNORE, 3, 4])                        # the first two are the prompt
everything = torch.tensor([1, 2, 3, 4])
for name, goal in (("everything", everything), ("the answer", target)):
    print(f"loss on {name}: {nn.functional.cross_entropy(scores, goal):.2f}")
```
```text
token                 ? <assistant>     Shipped          on           3         May       <end>
to predict            -           -     Shipped          on           3         May       <end>
loss on everything: 1.18
loss on the answer: 2.30
```

Nell'esempio con i numeri, il modello è bravissimo sui primi due token, che sono la domanda, e indovina a caso gli altri due. Contando tutto la loss sembra discreta (1,18). Guardando solo la risposta si vede il problema: 2,30, che è proprio il valore di chi sceglie a caso tra 10 possibilità ($\ln 10$, come nella lezione sull'entropia).

### Passo 7: quanta memoria serve

Durante il training non ci sono solo i pesi. Per ogni numero **che si impara** servono anche il gradiente e i due valori che Adam tiene in memoria.

```python
def gigabytes(numbers, bits): return numbers * bits / 8 / 1e9

model, rank, layers, wide = 8e9, 16, 32, 4096    # an 8-billion model, LoRA on 4 matrices per layer
adapter = layers * 4 * low_rank(wide, wide, rank)
print(f"adapter: {adapter / 1e6:.1f} million numbers, {adapter / model:.2%} of the model, "
      f"{gigabytes(adapter, 16) * 1000:.0f} MB")
rows = {"full fine-tuning": gigabytes(model, 16) + gigabytes(model, 16) + gigabytes(2 * model, 32),
        "LoRA":             gigabytes(model, 16) + gigabytes(adapter, 32) * 4,
        "QLoRA (4 bit)":    gigabytes(model, 4) + gigabytes(adapter, 32) * 4}
for name, gb in rows.items(): print(f"{name:17s} about {gb:5.1f} GB, plus the activations")
```
```text
adapter: 16.8 million numbers, 0.21% of the model, 34 MB
full fine-tuning  about  96.0 GB, plus the activations
LoRA              about  16.3 GB, plus the activations
QLoRA (4 bit)     about   4.3 GB, plus the activations
```

Da 96 a 16 GB, e a poco più di 4 con i pesi compressi. Non è tutto: vanno aggiunti i valori intermedi, che crescono con la lunghezza dei testi e il numero di esempi per volta. Con QLoRA su un modello da 8 miliardi, come ordine di grandezza metti in conto dai 10 ai 16 GB.

Per eseguirlo: `python learn.py run 34`.

## In produzione

### Con le librerie

Le librerie TRL e PEFT di Hugging Face fanno tutto quello che hai costruito, compresa la maschera:

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

data = load_dataset("json", data_files="examples.jsonl", split="train")   # prompt + completion
trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=data,
    args=SFTConfig(output_dir="my-adapter", num_train_epochs=3, learning_rate=2e-4),
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM"),
)
trainer.train()
trainer.save_model()                     # only the adapter: a few tens of MB
```

Ogni riga del file contiene una coppia `prompt` e `completion`. Con questo formato, la loss viene calcolata solo sulla seconda.

### I valori da cui partire

| Valore | Partenza | Se non va |
|---|---|---|
| rango `r` | 8 o 16 | alzalo se la loss di training resta alta |
| `lora_alpha` | il doppio di `r` | di solito non serve toccarlo |
| learning rate | da 0,0001 a 0,0002 | abbassalo se la loss salta |
| giri sui dati | da 1 a 3 | fermati quando la loss di **validazione** risale |

### I dati contano più di tutto

500 esempi letti e corretti da una persona valgono più di 20.000 generati e mai guardati. Il modello imita ciò che vede, errori compresi. Prima di addestrare:

- leggi almeno 100 esempi scelti a caso;
- elimina doppioni e contraddizioni: due richieste uguali con categorie diverse insegnano a tirare a caso;
- includi i casi in cui la risposta giusta è "non lo so" o "chiedi a una persona";
- togli i dati personali: un modello può ripeterli parola per parola;
- metti da parte un 10-20% di esempi per la prova finale, e non toccarli mai.

### Un esempio buono e tre da buttare

Compito: classificare le richieste in categorie, con una riga di spiegazione. Un buon esempio:

> **Richiesta:** Ho ricevuto la lampada ma il vetro è rotto, che faccio?
> **Risposta:** danni_trasporto. Il prodotto è arrivato rotto.

È breve, usa il nome esatto della categoria e spiega con parole prese dalla richiesta. Ora tre esempi che farebbero danni:

| Esempio | Che cosa insegna |
|---|---|
| "Vetro rotto" → `reso`, mentre altrove casi uguali sono `danni_trasporto` | a scegliere a caso tra le due |
| "Vetro rotto" → `danni_trasporto. Mi dispiace moltissimo per l'accaduto! Cercheremo di…` | a scrivere scuse che nessuno ha chiesto |
| "Ciao" → `danni_trasporto` | che quella categoria va bene quando non si sa |

Il secondo caso è istruttivo: il modello non distingue le parti che ti interessano dalle altre. Imita **tutto**: lunghezza, tono, punteggiatura, errori di battitura. Prima del training chiediti, per ogni esempio: "Vorrei mille risposte esattamente così?".

Controlla anche l'equilibrio. Se il 70% degli esempi è `spedizione`, il modello imparerà che nel dubbio conviene dire `spedizione`. Riduci le categorie troppo frequenti, o raccogli più casi di quelle rare.

### Il confronto che va fatto sempre

Tre colonne, sugli stessi casi di prova: il modello base con un buon prompt, il modello adattato, un modello più grande con un buon prompt. Per ognuno: qualità, costo per richiesta, tempo. Aggiungi una quarta prova su compiti **generici**, per misurare quanto ha dimenticato. Capita spesso che la prima colonna basti.

### E dopo?

Con il fine-tuning mostri la risposta giusta. A volte è più facile dire "tra queste due preferisco la prima". Per imparare dalle **preferenze** ci sono altri metodi, come **DPO**, che si usano di solito dopo questo passo e con le stesse librerie. Nel percorso AI Engineer c'è una lezione in cui lo costruisci da zero.

## Errori tipici

**Imparare anche le domande.** Senza maschera il modello diventa bravo a scrivere messaggi di clienti arrabbiati. Controlla le etichette di un esempio, stampandole.

**Il segnale di fine dimenticato.** Se manca negli esempi, il modello non sa quando fermarsi e continua fino al limite.

**Un formato diverso in produzione.** Addestrato con un certo modello di conversazione e usato con un altro, il modello perde gran parte di ciò che ha imparato. Usa lo stesso *chat template* nei due momenti.

**Insegnare fatti.** Con il fine-tuning su documenti aziendali il modello impara il **tono** dei documenti, e inventa i contenuti con sicurezza. Per i contenuti c'è il RAG.

**Prova finale con dati già visti.** Se le stesse richieste, magari riscritte, sono sia nel training sia nella prova, il risultato è gonfiato.

**Guardare solo la loss di training.** Scende sempre. È quella di validazione a dirti quando fermarti.

**Nessun confronto con il prompt.** Dopo due settimane di lavoro scopri che bastavano cinque esempi nel prompt.

## Le parole da ricordare

| Termine | Che cosa vuol dire |
|---|---|
| **Fine-tuning** | Continuare il training di un modello già addestrato, con dati propri. |
| **LoRA** | Lasciare fermi i pesi e imparare una piccola correzione. |
| **Rango** | In quante direzioni indipendenti può agire una matrice. |
| **Adapter** | Il file con la sola correzione. |
| **Congelare** | Escludere dei pesi dal training. |
| **Fondere (merge)** | Sommare la correzione ai pesi originali. |
| **QLoRA** | LoRA con i pesi originali compressi a 4 bit. |
| **Maschera** | Indicare quali token la loss deve ignorare. |
| **Dimenticanza catastrofica** | Perdere abilità precedenti imparandone una nuova. |
| **DPO** | Un metodo per imparare da coppie di risposte, una preferita all'altra. |

## Esercizio: Aggiungere LoRA a qualsiasi modello

Nella lezione la rete era una semplice lista di layer. I modelli veri sono annidati: blocchi dentro blocchi. Qui scrivi il cuore di una libreria come PEFT.

- **`LoRA.forward`**: il risultato del layer originale più la correzione, moltiplicata per la scala.
- **`inject`**: congela tutto il modello, poi sostituisce ogni layer lineare il cui nome è nell'elenco. *Suggerimento: prima raccogli l'elenco dei layer da cambiare, poi cambiali. Se modifichi il modello mentre lo scorri, finisci per avvolgere anche i layer appena creati.*
- **`adapter_state`**: solo i numeri che si imparano. È il piccolo file che salveresti.
- **`labels_for`**: unisce domanda e risposta, e mette `-100` su tutto ciò che la loss deve ignorare: la domanda e il riempimento finale.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 34
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Facile.** Calcola quanti numeri addestra LoRA di rango 16 su una matrice con 4.096 ingressi e 1.024 uscite, e quale percentuale è. *Suggerimento: `low_rank` accetta già due lati diversi.*
2. **Facile.** Nel passo 4 prova rango 1, 2, 4 e 16. Da quale rango in poi l'errore smette di migliorare? *Suggerimento: `add_lora(base, r=…)`. Ripeti con due semi diversi, prima di trarre conclusioni.*
3. **Media.** Riduci la dimenticanza: aggiungi ai 150 esempi nuovi 150 esempi del vecchio compito. Come cambiano le due colonne? *Suggerimento: qui i due compiti si contraddicono sugli stessi ingressi, quindi aspettati un compromesso. Che cosa servirebbe al modello per distinguerli?*
4. **Difficile.** Fai il fine-tuning di un piccolo modello open su un compito di classificazione, con almeno 300 esempi controllati da te. *Suggerimento: basta la GPU gratuita di un notebook online, con un modello da meno di un miliardo di pesi.*

**Hai finito quando** hai la tabella a tre colonne (base con prompt, modello adattato, modello grande) e sai dire quale useresti e perché.

## Mettiti alla prova

**1. L'assistente non conosce i prezzi aggiornati dei prodotti. Che cosa fai?**

- **A.** Fine-tuning ogni volta che un prezzo cambia
- **B.** Fornisci i prezzi nel contesto, con una ricerca o un tool
- **C.** Usi un rango più alto

<details>
<summary>Risposta</summary>

**B.** Il fine-tuning insegna comportamenti. I fatti che cambiano vanno messi nel contesto.

</details>

**2. Una matrice 4096 × 4096 ha circa 16,8 milioni di numeri. Con LoRA di rango 8 quanti ne addestri?**

- **A.** Circa 65 mila
- **B.** 8
- **C.** Circa 2 milioni

<details>
<summary>Risposta</summary>

**A.** 8 × (4096 + 4096) = 65.536, cioè lo 0,4%.

</details>

**3. Perché la matrice B parte da zero?**

- **A.** Per risparmiare memoria
- **B.** Per evitare l'overfitting
- **C.** Così all'inizio la correzione è nulla e il modello si comporta come l'originale

<details>
<summary>Risposta</summary>

**C.** Si parte da un modello che funziona, e ci si allontana solo quanto serve.

</details>

**4. Perché nel training la domanda dell'utente viene mascherata?**

- **A.** Per privacy
- **B.** Perché vogliamo che il modello impari a scrivere le risposte, non le domande
- **C.** Perché è troppo lunga

<details>
<summary>Risposta</summary>

**B.** Il modello la legge, ma la loss non la conta.

</details>

**5. Il fine-tuning ha migliorato il nuovo compito. Che cos'altro devi misurare?**

- **A.** Il numero di parametri
- **B.** La loss di training
- **C.** Se il modello è peggiorato in ciò che sapeva fare prima

<details>
<summary>Risposta</summary>

**C.** Si chiama dimenticanza catastrofica. Succede anche con LoRA.

</details>

## Per approfondire

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [Hugging Face TRL: SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)

---

[← 33. Imparare con pochi dati etichettati](../33-few-labels/README.it.md) &nbsp;·&nbsp; [35. Valutare un'applicazione LLM →](../35-llm-evals/README.it.md)
