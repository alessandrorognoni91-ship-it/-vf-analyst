# VF Analyst su Raspberry Pi

Dashboard ECMO che parte da sola all'accensione del Raspberry, si vede sul monitor HDMI,
importa da sola i CSV da chiavetta USB e riceve i dati live dalla porta seriale (RJ45) della console VitalFlow.

## Cosa serve
- Raspberry Pi 3 B+ o 4 con alimentatore adeguato, microSD 32-64 GB classe 10/A1, monitor HDMI
- Per il live: cavo **RJ45-RS232**, **adattatore null-modem** e **adattatore RS232-USB** (vedi sezione "Collegamento alla console")
- Una chiavetta USB (per i CSV)
- Un PC per preparare la microSD

## 1. Preparare la microSD
1. Installa **Raspberry Pi Imager** e scegli **Raspberry Pi OS (64-bit) con Desktop**
   (serve il Desktop: la dashboard si apre in un browser sullo schermo; la versione "Lite" non basta).
2. Nelle impostazioni avanzate imposta nome utente, password, Wi-Fi e abilita **SSH**.
3. Scrivi la scheda, inseriscila nel Pi, collega il monitor e accendi.

## 2. Copiare il pacchetto sul Pi
Dal tuo PC (sostituisci `pi` con il tuo nome utente):
```
scp vf_analyst_raspberry.zip pi@raspberrypi.local:~
ssh pi@raspberrypi.local
sudo apt install -y unzip
unzip vf_analyst_raspberry.zip
cd vf_analyst
chmod +x install.sh uninstall.sh
```
In alternativa copia lo zip con una chiavetta ed estrailo nella cartella home.

## 3. Installare
```
./install.sh --kiosk
```
Richiede 5-10 minuti (scarica pandas, scikit-learn ecc.). Al termine vedi
`OK: VF Analyst e' attivo`. Riavvia con `sudo reboot`: dopo l'avvio del desktop la dashboard
si apre a schermo intero. Senza `--kiosk` apri a mano `http://localhost:8501` nel browser.

Opzione `--lan`: rende la dashboard visibile anche da altri PC della rete
(`http://raspberrypi.local:8501`). Non c'e' password: usala solo su una rete fidata.

## 4. Uso quotidiano
**Da chiavetta USB:** esporta il CSV dalla console, inserisci la chiavetta nel Pi, scegli
"Open CSV Mode". Entro ~5 secondi il caso compare e viene selezionato. Lo stesso file non
viene importato due volte. I dati restano salvati in `data/vf.db` anche dopo lo spegnimento.

**Live dalla console (porta seriale):** scegli "Open Live Mode".
- "Simulation" funziona subito, senza macchina: serve per demo e prove.
- "VitalFlow console - serial cable" legge il flusso della console (vedi sotto).
- "Network gateway" serve solo se un convertitore esterno pubblica i dati in rete (HL7/MLLP o JSON).
  La console in se' non ha una porta Ethernet.

## Collegamento alla console VitalFlow (porta seriale RJ45)
Fonte: istruzioni d'uso della console, Appendice B "Information for data transmission".

**Catena di collegamento**
`console (porta RJ45 sul retro)` -> cavo RJ45-RS232 -> adattatore null-modem -> adattatore RS232-USB -> porta USB del Pi.
Non usare la porta USB laterale della console: e' solo per chiavette USB.

**Sulla console:** Menu -> Advanced settings (serve il codice del servizio tecnico) -> Data Export ->
attiva **Data streaming**.

**Parametri fissi:** 115200 baud, 8 bit dati, nessuna parita', 1 bit di stop, nessun controllo di flusso.
La console solo trasmette: il programma ascolta soltanto e non scrive mai sulla porta.

**Prima prova (consigliata, senza il programma)**
```
cd ~/vf_analyst
.venv/bin/python serial_capture.py --list
.venv/bin/python serial_capture.py --port /dev/ttyUSB0 --seconds 120
```
Salva la registrazione grezza (`capture_*.bin`) e stampa un rapporto: messaggi riconosciuti, ordine dei
byte, variante CRC, testi dello stato allarme. Se qualcosa non decodifica, invia quel file.
Una registrazione si puo' rianalizzare con `serial_capture.py --decode capture_XXXX.bin`.

**Poi nella dashboard:** Live -> "VitalFlow console - serial cable" -> scegli la porta -> Start.
Il pannello "Serial link details" mostra lo stato del collegamento. Tutti i byte ricevuti vengono
salvati anche in `data/serial_raw_*.bin` (disattiva con `VF_SERIAL_RAWLOG=off`).
I dati arrivano anche piu' volte al secondo: la dashboard ne conserva una riga al secondo.

**Punti da verificare al primo collegamento** (il documento non li specifica; il programma li rileva da solo
e li mostra nel pannello): algoritmo CRC32, ordine dei byte dei numeri, testo di "Overall alarm status" quando
non c'e' allarme, formato di data/ora, unita' della saturazione (il documento scrive "mmHg", l'export USB usa %).

**Sicurezza:** il documento richiede che i dispositivi collegati alla console rispettino IEC 60950-1 o IEC 60601-1.
Usa il collegamento solo in ambiente di prova/non clinico, salvo autorizzazione dell'ingegneria clinica;
per uso clinico servono un adattatore seriale con isolamento galvanico e alimentazione conforme.

## 5. Comandi utili
```
sudo systemctl status vf-analyst      # stato
sudo systemctl restart vf-analyst     # riavvio
journalctl -u vf-analyst -n 50        # ultimi messaggi / errori
```
**Aggiornare:** sostituisci i file `.py` nella cartella e lancia `sudo systemctl restart vf-analyst`.
**Backup:** copia `data/vf.db`. **Rimuovere:** `./uninstall.sh` (i dati restano).

## Limiti da conoscere
- Pacchetto provato su Linux (Python 3.13) con test automatici: avvio del server, importazione
  da una finta chiavetta con `caselog_29.csv`, database su file, ricezione HL7/MLLP simulata.
  **Non e' stato provato su un Raspberry Pi reale**: l'installazione e il kiosk al boot vanno
  verificati sul tuo dispositivo.
- Strumento di ricerca/dimostrazione: non validato clinicamente, non sostituisce il monitoraggio
  standard e non va usato per decisioni sul paziente.
