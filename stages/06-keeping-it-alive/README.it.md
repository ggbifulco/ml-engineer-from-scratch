[ML Engineer from scratch](../../README.it.md)

# Modulo 6: Monitorare e migliorare

Come dimostrare che il modello è utile, accorgersi quando peggiora e farlo crescere.

[English](README.md) · Italiano

## Lezioni

- **23. [A/B test per i modelli](23-ab-testing/README.it.md)** (60 min): Dimensione del campione, metriche di controllo e trappole statistiche.
- **24. [Drift: quando i dati cambiano](24-drift-monitoring/README.it.md)** (60 min): Tenere sotto controllo input, output e prestazioni prima che se ne accorgano gli utenti.
- **25. [CI/CD per il machine learning](25-ci-cd-ml/README.it.md)** (60 min): Testare codice, dati e modello, e fare deploy sapendo di poter tornare indietro.
- **26. [Quantizzazione: gli stessi pesi in meno bit](26-quantization/README.it.md)** (70 min): Scale, zero point e calibrazione per avere modelli più piccoli e veloci.
- **27. [Training su più GPU](27-distributed-training/README.it.md)** (70 min): Data parallelism, gradient accumulation e quando ne vale davvero la pena.

## Progetto: Progetto finale: sei mesi di produzione in una settimana

Simula sei mesi di traffico sul tuo servizio, fatti nascondere drift e guasti da un'altra persona e gestisci tutto come se fosse reale.

Circa 28 ore. **Hai finito quando:**

- [ ] Hai trovato tutti i guasti e annotato quanto tempo ci è voluto
- [ ] Il quality gate ha approvato un retraining e ne ha bloccato un altro
- [ ] Hai pubblicato un post-mortem degli incidenti, senza cercare colpevoli
