[ML Engineer from scratch](../../README.it.md)

# Modulo 9: Il cloud

*Livello: Professionista.* Far girare training e modelli su computer a noleggio, con i permessi giusti e senza sorprese in fattura.

[English](README.md) · Italiano

## Lezioni

- **44. [Le basi del cloud: permessi, reti, segreti e costi](44-cloud-basics/README.it.md)** (130 min): Prima di mettere online qualcosa devi sapere chi può toccarlo, chi può raggiungerlo e quanto costa quando non lo usa nessuno. Costruisci in miniatura il controllo dei permessi, un firewall, i link a tempo e una bolletta con i prezzi veri.
- **45. [Deploy sul cloud: container, Kubernetes e Terraform](45-cloud-deploy/README.it.md)** (130 min): Dove far girare un'app AI, quante copie servono e chi le rimette in piedi quando cadono. Scrivi in miniatura il ciclo di Kubernetes, un autoscaler e il piano di Terraform, poi vedi quelli veri.
- **46. [Piattaforme ML sul cloud: SageMaker, Azure ML e model registry](46-ml-platforms-cloud/README.it.md)** (140 min): Un notebook con GPU dimenticato acceso costa 1.285 dollari al mese. Ricostruisci in piccolo i quattro pezzi di ogni piattaforma, dal job di training all'endpoint, e impari a scegliere quello che costa meno.

## Progetto: Il tuo servizio, sul cloud

Porta sul cloud il servizio del modulo precedente: training su richiesta, registro dei modelli e API, con un tetto di spesa deciso prima di cominciare.

Circa 14 ore. **Hai finito quando:**

- [ ] Training e API hanno ruoli separati, con i soli permessi necessari
- [ ] Una versione nuova va online solo dopo un'approvazione, e tornare indietro richiede un comando
- [ ] Hai stimato il costo mensile, l'hai confrontato con quello reale e alla fine hai spento tutto
