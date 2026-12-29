[ML Engineer from scratch](../../README.it.md)

# Modulo 11: Verso un ruolo senior

*Livello: Senior.* Preparazione a ruoli senior: leggere un paper con occhio critico, capire come si addestrano i modelli grandi, mantenere una promessa di servizio, progettare un sistema intero e far accettare una decisione.

[English](README.md) · Italiano

## Lezioni

- **53. [Leggere un paper e rifarne l'esperimento](53-reading-papers/README.it.md)** (160 min): Ogni settimana esce un metodo che batte tutti. Impari a capire in cinque minuti se ti serve, a rifarne l'esperimento con dieci semi, a smontarlo pezzo per pezzo e a scoprire quanto resta con un confronto leale.
- **54. [Training distribuito: quando una GPU non basta](54-distributed-training/README.it.md)** (135 min): Il modello non entra in memoria, oppure il training dura un mese. Scopri dove finiscono i gigabyte, come si divide il lavoro tra più GPU e perché con il doppio delle schede non vai al doppio della velocità.
- **55. [Addestrare un modello grande: budget, dati, guasti](55-large-model-training/README.it.md)** (170 min): Un training da settimane si può provare una volta sola. Impari a prevederne il risultato con run piccoli, a ripulire i dati dai doppioni, a salvare al momento giusto e a ripartire esattamente da dove eri.
- **56. [Profiling: dove finiscono tempo e memoria, su CPU e GPU](56-profiling-performance/README.it.md)** (160 min): Prima di ottimizzare si misura. Costruisci un profiler, scopri perché la stessa somma può essere dieci volte più lenta, che cosa frena davvero una GPU e come si misura senza farsi ingannare.
- **57. [Affidabilità: promesse misurabili, carico e incidenti](57-reliability-slo/README.it.md)** (170 min): Un servizio che funziona non basta: deve continuare a funzionare. Fissi un obiettivo, costruisci allarmi che suonano solo quando serve, trovi il punto in cui il sistema crolla e impari da un guasto.
- **58. [Progettare un sistema ML dall'inizio alla fine](58-ml-system-design/README.it.md)** (150 min): «Vogliamo bloccare le frodi con l'AI.» Da dove cominci? Un metodo in otto passi, con i conti da fare a ogni passo, applicato a due casi completi. È anche la domanda che fanno ai colloqui.
- **59. [Guidare un progetto tecnico: decidere, scrivere, far crescere](59-technical-leadership/README.it.md)** (150 min): La parte del lavoro senior che non è codice. Stimi con onestà, scegli tra costruire e comprare con i numeri, scrivi un design doc, fai code review utili e trovi i punti in cui la squadra dipende da una persona sola.

## Progetto: Progetto finale: un antifrode da salvare

Erediti un sistema antifrode già online. Il training promette più di quanto il modello mantiene, l'allarme non suona mai e un modello sbagliato può andare online di venerdì sera. Ci sono dodici guasti: trovali con le misure, riparali e difendi le tue scelte.

Circa 24 ore. **Hai finito quando:**

- [ ] Tutte le promesse di check.py sono mantenute, tre volte di fila
- [ ] Per ogni guasto hai scritto come l'hai trovato, la misura prima e la misura dopo
- [ ] Un documento di due pagine spiega le scelte, le alternative scartate e quando non basteranno più
- [ ] Hai difeso il documento davanti a una persona del mestiere, e hai annotato che cosa ti ha fatto cambiare

**[Apri il progetto](project/README.it.md)**
