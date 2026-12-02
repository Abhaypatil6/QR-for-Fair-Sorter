# Suction pick: Fairino FR10 + Orbbec Gemini 2

Before you start: robot on at `192.168.58.2` (laptop Ethernet at `192.168.58.24/24`), Gemini 2 on a USB 3 port, Ubuntu 22.04.

## 1. Install (once)

```bash
sudo apt install python3.10-venv
cd FoundationPose
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-pick.txt
pip install --no-deps pyorbbecsdk2==2.1.2

# camera USB permission (then unplug and replug the camera)
sudo bash "$(python -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('pyorbbecsdk').origin))")/shared/install_udev_rules.sh"

# only for the RViz simulation
sudo apt install ros-humble-desktop
```

## 2. Run (every time)

```bash
cd FoundationPose
source .venv/bin/activate
cd suction_pick

python run.py bin              # window: pick the bin, then Enter to save (robot does not move)
                               #   Enter = auto surface, 1-9 = other surface,
                               #   M = click the 4 bin corners, R = redo clicks, Q = quit
python run.py bin --auto       # no window: largest surface fully in view
python run.py pick             # dry run: plans the pick, nothing moves
python run.py sim              # watch the planned pick in RViz
python run.py pick --execute   # pick one parcel (type y to confirm)
```

## 3. Continuous pick (terminal)

```bash
cd FoundationPose && source .venv/bin/activate && cd suction_pick
python run_qr.py                # dry run, repeated: scans + plans, nothing moves
python run_qr.py --execute      # LIVE, repeats until Ctrl+C (type y to start)
python run_qr.py --execute --boxes_per_scan 4 --max_cycles 20
```

**Simulation (no robot, no camera):** `python run_qr.py --sim` runs the same loop on the digital twin and shows it
live in RViz2: the FR10 moving, the bin, the parcels, the parcel in the gripper (suction cups green) and the phase.
Options: `--parcels 8`, `--time_scale 2` (2x faster), `--max_cycles 4`, `--no_rviz`, `--no_view`.

Two live windows open: **Planning camera (Orbbec)** and **QR camera (Razer)** (`--no_view` = no windows).
One scan numbers the boxes; up to `--boxes_per_scan` (default 4) are picked in that order without a new scan, then
the bin is scanned again. Per box: pick -> go `--qr_raise_mm` higher -> QR scan position -> look for the QR code ->
only if none is seen turn J6, then the pre-tilt position -> home -> hold -> release.

* **Ctrl+C** = finish the parcel in the gripper, release it at home, then stop. **Ctrl+C twice** = emergency stop
  (suction is left as it is, so a held parcel is not dropped). The pendant E-stop always works.

### Which camera reads the QR code?

QR codes are read ONLY from the webcam (Razer Kiyo X, `/dev/video2`). The Orbbec Gemini 2 is used for depth / planning only.
`/dev/video` numbers change after replugging / reboot, so the QR webcam is found by NAME (`QR_CAMERA_NAME = "Razer"` in
`suction_pick/settings/devices.py`, `QR_CAMERA_INDEX = -1` = automatic). To force a number: edit `QR_CAMERA_INDEX` there, or use `--qr_camera N` . A number that is wrong (e.g. now the Orbbec) falls back to the Razer found by name.
