[ML Engineer from scratch](../../README.it.md)

# Modulo 10: Monitorare e migliorare

Come dimostrare che il modello è utile, accorgersi quando peggiora, farlo crescere e progettare un sistema intero.

[English](README.md) · Italiano

## Lezioni

- **45. [A/B test: il modello nuovo serve davvero?](45-ab-testing/README.it.md)** (140 min): Un modello più accurato può far guadagnare meno. L'unico modo per saperlo è provarlo su metà degli utenti. Impari a farlo bene: quante persone servono, quanto aspettare e come non illudersi.
- **46. [Drift: accorgersi che il mondo è cambiato](46-drift-monitoring/README.it.md)** (140 min): Un modello non si rompe: invecchia. I clienti cambiano, i prezzi salgono, i truffatori imparano. Costruisci un sistema che se ne accorge in tempo, senza svegliarti ogni notte per niente.
- **47. [CI/CD per il machine learning: rilasciare senza paura](47-ci-cd-ml/README.it.md)** (135 min): Un modello può avere una metrica migliore e comportarsi peggio. Costruisci i controlli automatici che lo scoprono prima dei clienti: test sul codice, sul comportamento, sui gruppi e sulla versione esatta.
- **48. [MLOps: tenere in vita un modello per anni](48-mlops/README.it.md)** (150 min): Mettere online un modello è l'inizio. Costruisci in piccolo il ciclo completo: versioni di dati e modelli, regole per riaddestrare, promozione, rollback e il percorso all'indietro da una risposta ai dati.
- **49. [Quantizzazione: modelli più piccoli](49-quantization/README.it.md)** (95 min): Un modello che occupa 16 GB può stare in 4, quasi senza perdere qualità. Vedi come si arrotondano milioni di pesi, perché un solo numero può rovinare tutto e come si rimedia.
- **50. [Training distribuito: quando una GPU non basta](50-distributed-training/README.it.md)** (135 min): Il modello non entra in memoria, oppure il training dura un mese. Scopri dove finiscono i gigabyte, come si divide il lavoro tra più GPU e perché con il doppio delle schede non vai al doppio della velocità.
- **51. [Progettare un sistema ML dall'inizio alla fine](51-ml-system-design/README.it.md)** (150 min): «Vogliamo bloccare le frodi con l'AI.» Da dove cominci? Un metodo in otto passi, con i conti da fare a ogni passo, applicato a due casi completi. È anche la domanda che fanno ai colloqui.

## Progetto: Progetto finale: sei mesi di produzione in una settimana

Simula sei mesi di traffico sul tuo servizio, fatti nascondere drift e guasti da un'altra persona e gestisci tutto come se fosse reale.

Circa 28 ore. **Hai finito quando:**

- [ ] Hai trovato tutti i guasti e annotato quanto tempo ci è voluto
- [ ] Il quality gate ha approvato un retraining e ne ha bloccato un altro
- [ ] Hai pubblicato un post-mortem degli incidenti, senza cercare colpevoli
