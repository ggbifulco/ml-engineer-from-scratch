[ML Engineer from scratch](../../README.it.md)

# Modulo 10: Monitorare e migliorare

*Livello: Professionista.* Come dimostrare che il modello è utile, con o senza un esperimento, accorgersi quando peggiora e aggiornarlo senza rischi.

[English](README.md) · Italiano

## Lezioni

- **47. [A/B test: il modello nuovo serve davvero?](47-ab-testing/README.it.md)** (140 min): Un modello più accurato può far guadagnare meno. L'unico modo per saperlo è provarlo su metà degli utenti. Impari a farlo bene: quante persone servono, quanto aspettare e come non illudersi.
- **48. [Causal inference: misurare un effetto senza A/B test](48-causal-inference/README.it.md)** (170 min): Chi riceve il coupon spende di più. Ma è merito del coupon? Impari a distinguere causa e correlazione quando non puoi fare un esperimento, con quattro metodi, i controlli che li smentiscono e i loro limiti.
- **49. [Drift: accorgersi che il mondo è cambiato](49-drift-monitoring/README.it.md)** (140 min): Un modello non si rompe: invecchia. I clienti cambiano, i prezzi salgono, i truffatori imparano. Costruisci un sistema che se ne accorge in tempo, senza svegliarti ogni notte per niente.
- **50. [CI/CD per il machine learning: rilasciare senza paura](50-ci-cd-ml/README.it.md)** (135 min): Un modello può avere una metrica migliore e comportarsi peggio. Costruisci i controlli automatici che lo scoprono prima dei clienti: test sul codice, sul comportamento, sui gruppi e sulla versione esatta.
- **51. [MLOps: tenere in vita un modello per anni](51-mlops/README.it.md)** (150 min): Mettere online un modello è l'inizio. Costruisci in piccolo il ciclo completo: versioni di dati e modelli, regole per riaddestrare, promozione, rollback e il percorso all'indietro da una risposta ai dati.
- **52. [Quantizzazione: modelli più piccoli](52-quantization/README.it.md)** (95 min): Un modello che occupa 16 GB può stare in 4, quasi senza perdere qualità. Vedi come si arrotondano milioni di pesi, perché un solo numero può rovinare tutto e come si rimedia.

## Progetto: Sei mesi di produzione in una settimana

Simula sei mesi di traffico sul tuo servizio, fatti nascondere drift e guasti da un'altra persona e gestisci tutto come se fosse reale.

Circa 28 ore. **Hai finito quando:**

- [ ] Hai trovato tutti i guasti e annotato quanto tempo ci è voluto
- [ ] Il quality gate ha approvato un retraining e ne ha bloccato un altro
- [ ] Hai pubblicato un post-mortem degli incidenti, senza cercare colpevoli
