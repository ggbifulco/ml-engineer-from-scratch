[ML Engineer from scratch](../../README.it.md)

# Tappa 5: Dal modello al sistema

Pipeline ripetibili, esperimenti tracciati, un'API di cui fidarsi.

[English](README.md) · Italiano

## Lezioni

- **19. [Dal notebook alla pipeline](19-ml-pipelines/README.it.md)** (65 min): Passi riproducibili, dati validati e un solo artefatto da spostare.
- **20. [Esperimenti che si possono difendere](20-experiment-tracking/README.it.md)** (55 min): Tracciamento, ricerca di iperparametri e confronti con incertezza.
- **21. [Mettere un modello dietro un'API](21-model-serving/README.it.md)** (70 min): Contratti, test, container e rilasci che si possono annullare.
- **22. [Lo scarto tra training e produzione](22-training-serving-skew/README.it.md)** (60 min): Una sola definizione per ogni feature, calcolata al momento giusto.

## Progetto: Servizio di previsione completo

Dalla sorgente dati all'API in un container: un solo comando per riaddestrare, uno per rilasciare, uno per tornare indietro.

Circa 18 ore. **È finito quando:**

- [ ] Dati corrotti fermano la pipeline con un messaggio chiaro
- [ ] Cambio di versione senza richieste fallite
- [ ] Controllo di parità tra feature offline e online
