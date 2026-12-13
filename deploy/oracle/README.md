# Deploy on Oracle Cloud Always Free

Runs the web demo **and** the public API ([../../API_GUIDE.md](../../API_GUIDE.md)) 24/7 on a free
Oracle VM with HTTPS. Your Mac can be off.

## 1. Create the account (you, once)
1. Sign up at https://signup.cloud.oracle.com — choose a **home region** close to you (it cannot be
   changed later). A card is needed for identity check; Always Free resources are not charged.

## 2. Create the VM
1. Menu → **Compute → Instances → Create instance**.
2. **Image:** Canonical **Ubuntu 24.04**.
3. **Shape:** Change shape → **Ampere** → `VM.Standard.A1.Flex`, **4 OCPU, 24 GB memory**
   (shows "Always Free-eligible"). If it says "out of capacity", try 2 OCPU / 12 GB or another
   availability domain, or try again later.
4. **Networking:** keep "Create new virtual cloud network" and **Assign a public IPv4 address**.
5. **SSH keys:** "Generate a key pair for me" → **Save private key** (e.g. `~/Downloads/ssh-key.key`).
6. **Create.** When it is Running, copy the **Public IP address**.

## 3. Open ports 80 and 443 in Oracle's network
Instance page → **Subnet** link → **Security List** (Default...) → **Add Ingress Rules**:
- Source CIDR `0.0.0.0/0`, IP protocol TCP, destination port **80**
- Same again for port **443**

## 4. Install (one command)
```bash
chmod 600 ~/Downloads/ssh-key.key
ssh -i ~/Downloads/ssh-key.key ubuntu@<PUBLIC_IP>
curl -fsSL https://raw.githubusercontent.com/Ba1jaa/mongolian-medical-speech/main/deploy/oracle/setup.sh | bash
```
It prints the web address (`https://<ip-with-dashes>.sslip.io`), the API docs address and your API key.
The first start downloads the models (2–5 minutes).

## Everyday commands (on the server)
| What | Command |
|---|---|
| Live log | `sudo journalctl -u medspeech -f` |
| Restart | `sudo systemctl restart medspeech` |
| Update to the latest GitHub code | re-run the `curl ... setup.sh \| bash` line |
| Show / change API keys | `sudo nano /etc/medspeech.env` (comma-separated `API_KEYS`), then restart |
| Use another ASR model | change `ASR_MODEL=` in `/etc/medspeech.env`, then restart |

Idle Always Free VMs can be reclaimed by Oracle if CPU stays very low for 7 days; normal demo
traffic or an upgrade to Pay-As-You-Go (still free within the Always Free limits) avoids that.
