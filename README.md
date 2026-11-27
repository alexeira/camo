# Camo

MVP multi-cámara en vivo en Go + WebRTC para vigilar a tus gatos desde cualquier navegador conectado por Tailscale o LAN, sin servicios de terceros ni recodificación de video.

Permite tener **dos (o más) cámaras en paralelo** en una sola pantalla (`/view`):
- **`living`** (u otro nombre): la webcam del notebook sirviendo el hub en `http://localhost:8080/camera`.
- **`pieza`**: el celular Android viejo con la app **Camo** transmitiendo directamente por **Tailscale** (`http://<IP-TAILSCALE-NOTEBOOK>:8080`), sin depender del Wi-Fi (funciona incluso por 4G/5G si ambos tienen Tailscale activo).

> [!WARNING]
> **camo-server no tiene autenticación.** Cualquiera que llegue al puerto HTTP puede ver las cámaras, escuchar el audio, llamar y borrar zonas. Expónlo solo dentro de una red de confianza: Tailscale, o una LAN con firewall (la instalación de la sección 3 abre los puertos solo en `tailscale0`). No lo publiques directo a internet.

## 1. Estructura del repositorio

```text
camo/
├── AGENTS.md                         # Convenciones de proceso para agentes
├── sgconfig.yml                      # Configuración de ast-grep (ruleDirs: lint/rules)
├── lint/rules/.gitkeep               # Reglas de lint propias (vacío hasta haber errores reales)
├── docs/agents/errors/             # Registro de errores de agentes (ver sección 7)
├── scripts/
│   ├── agent-check.sh                # Valida errores + corre scripts/lint.sh
│   └── lint.sh                       # ast-grep + go vet + golangci-lint
├── .githooks/pre-commit
├── deploy/arch/                      # Units systemd y archivos de ejemplo para /etc/camo
├── vision/                           # Worker camo-vision en Python (YOLO + zonas + VLM) y presencia
├── server/                           # Servidor WebRTC multi-cámara en Go (notebook)
│   ├── go.mod
│   ├── cmd/camo-server/main.go       # Entrypoint HTTP + logging de IPs Tailscale y LAN
│   └── internal/
│       ├── relay/
│       │   ├── sink.go               # Interfaz PacketTap (punto de extensión Fase 2)
│       │   ├── hub.go                # Hub multi-cámara con pion/webrtc/v4 (sin recodificar)
│       │   └── hub_test.go
│       └── httpapi/
│           ├── server.go             # /view, /camera, /api/status, /api/publish?cam=, /api/view?cam=
│           ├── server_test.go
│           └── web/
│               ├── embed.go
│               ├── camera.html       # Emisor web para la cámara del notebook
│               └── view.html         # Grilla multi-cámara en vivo
└── app/                              # App emisora Android con MyGo
    ├── go.mod
    ├── mygo.json                     # minSdk 26, permiso CAMERA, frontendDist
    ├── main.go                       # Ventana WebView + permisos cámara + bindings Go
    ├── signal.go                     # Proxy HTTP de señalización + KeepAwake + SystemBars
    ├── signal_test.go
    ├── screen/                       # Plugin nativo Android para atenuar brillo al 1%
    │   ├── mygo-plugin.json
    │   ├── screen.go
    │   └── android/ScreenPlugin.kt
    └── frontend/
        └── index.html                # Nombre de cámara + getUserMedia 720p + WebRTC sendonly
```

---

## 2. Compilar e instalar la APK por `adb`

### Requisitos previos
1. **Go 1.27+**.
2. **JDK 17** (`openjdk@17`), **Android SDK (API 36)**, **Android NDK** y **Platform Tools (`adb`)**.
3. En el celular Android viejo: **Opciones de desarrollador** → activar **Depuración USB** o **Depuración inalámbrica**.

### Compilar e instalar
```sh
cd app
go tool mygo doctor
go tool mygo build -platform android/arm64

adb devices
adb install -r dist/android/camo-0.1.0.apk
adb shell pm grant io.github.alexeira.camo android.permission.CAMERA
adb shell am start -n io.github.alexeira.camo/dev.mygo.MyGoActivity
```

---

## 3. Home server headless en Arch Linux (24/7 sin navegador)

Para que tu notebook con Arch Linux sirva como home server y publique automáticamente su propia webcam (`/dev/video0` como `living`):

1. **En Arch Linux**, instala `ffmpeg` (y opcionalmente `v4l-utils` para inspeccionar formatos):
   ```sh
   sudo pacman -S --needed ffmpeg v4l-utils
   ```
2. **Compila el binario Linux estático desde macOS** (ya generado en `server/bin/camo-server-linux-amd64`):
   ```sh
   cd server
   CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o bin/camo-server-linux-amd64 ./cmd/camo-server
   ```
3. **Instala binario, reglas UFW y servicio `systemd` en Arch** ([deploy/arch/camo-server.service](deploy/arch/camo-server.service)):
   ```sh
   sudo install -m 755 camo-server-linux-amd64 /usr/local/bin/camo-server
   sudo install -m 644 camo-server.service /etc/systemd/system/camo-server.service
   sudo ufw allow in on tailscale0 to any port 8080 proto tcp comment 'camo HTTP'
   sudo ufw allow in on tailscale0 to any port 8443 proto udp comment 'camo WebRTC'
   sudo systemctl daemon-reload
   sudo systemctl enable --now camo-server
   journalctl -u camo-server -f
   ```
   *(La unidad fija `CAMO_UDP_PORT=8443` y `CAMO_LOCAL_CAM_FORMAT=mjpeg` para que todo el tráfico WebRTC pase por un único puerto UDP solo dentro de `tailscale0`).*
4. **Si dejas la tapa del notebook cerrada** (opcional): en `/etc/systemd/logind.conf` configura `HandleLidSwitch=ignore` y `HandleLidSwitchExternalPower=ignore`, luego `sudo systemctl restart systemd-logind`.

---

## 4. Cómo usar 2 cámaras por Tailscale (sin depender del Wi-Fi)

### Paso A — Arrancar el servidor en el notebook
El servidor escucha en todas las interfaces (`:8080` por defecto), incluyendo `localhost`, Tailscale (`utun`/`tailscale0`) y LAN:
```sh
cd server
go run ./cmd/camo-server
```
*(En Arch Linux con webcam headless sin navegador, el servicio `camo-server.service` ya lo arranca con `CAMO_LOCAL_CAM=living:/dev/video0`; en un Mac/Windows o si prefieres navegador, usa el Paso B).*

### Paso B — Cámara del notebook (`living`)
En el mismo notebook, abre en el navegador:
- `http://localhost:8080/camera`
- Nombre de cámara: `living` (o el que prefieras), elige la webcam y pulsa **Iniciar cámara**.
- Usa ICE loopback para no depender del Wi-Fi del notebook mientras tenga enlace hacia fuera por cable o hotspot/Tailscale.

### Paso C — Cámara del celular (`pieza`) por Tailscale
1. Asegúrate de tener **Tailscale** activo en el celular viejo (aunque esté solo con datos móviles 4G/5G o en otra red sin compartir Wi-Fi).
2. En la app **Camo**:
   - **Nombre de cámara**: `pieza`
   - **URL del servidor**: `http://<IP-TAILSCALE-NOTEBOOK>:8080` (ej. `http://100.x.y.z:8080`)
3. Pulsa **Probar conexión** (`Servidor OK`) → **Iniciar cámara**.
4. Si cambia la red (Wi-Fi ↔ datos móviles), la app detecta el evento `online` y reconecta automáticamente manteniendo el enlace Tailscale.

### Paso D — Ver todas las cámaras en vivo
Abre desde el navegador del trabajo, el notebook o tu teléfono personal conectado a la tailnet:
- **Todas las cámaras en grilla**: `http://<IP-TAILSCALE-NOTEBOOK>:8080/view`
- **Solo una cámara**: `http://<IP-TAILSCALE-NOTEBOOK>:8080/view?cam=pieza`

> [!NOTE]
> Si un visor detrás de firewall corporativo estricto no logra conectar UDP directo, puedes añadir un STUN opcional: `camo-server -stun stun:stun.l.google.com:19302`.

---

## 4. Pantalla atenuada vs. apagada en Android con MyGo

- **Implementado**: `mygo.Power.KeepAwake("Camo streaming", true)` activa `FLAG_KEEP_SCREEN_ON`; el botón **Atenuar pantalla** oculta el `<video>` local, muestra un overlay negro `#000000`, oculta las barras del sistema y baja el brillo de la ventana al 1% (`screenBrightness = 0.01f`) vía [app/screen/android/ScreenPlugin.kt](app/screen/android/ScreenPlugin.kt). Doble toque despierta la UI.
- **Alternativa para pantalla 100% apagada**: Android 9+ detiene la cámara del WebView al apagar la pantalla con el botón físico (`onStop()`). Para eso habría que migrar a un `ForegroundService` nativo (`foregroundServiceType="camera"`) en Kotlin con CameraX + `libwebrtc`.

---

## 5. Preparación para Fase 2 (detección por zonas y eventos)

[server/internal/relay/sink.go](server/internal/relay/sink.go) recibe ahora el identificador de cada cámara:

```go
type PacketTap interface {
    OnVideoRTP(cameraID string, codec webrtc.RTPCodecCapability, pkt *rtp.Packet)
}
```

En Fase 2 bastará con registrar un worker con `hub.RegisterTap("vision", worker)` para decodificar solo frames periódicos de cada cámara (`living`, `pieza`), evaluar sus zonas (`pieza`, `plato`, `agua`, `arenero`) y emitir eventos tipo `"Luna tomó agua"` sin afectar el reenvío en vivo.

---

## 6. Detección de gatos (`vision/`) y presencia

`vision/` es el worker `camo-vision` (YOLO11 ONNX + movimiento por zonas + verificación VLM) que corre en Arch desde `/opt/camo-vision` con [deploy/arch/camo-vision.service](deploy/arch/camo-vision.service). Su configuración privada (`CAMO_VLM_*`, la API key del VLM) vive en `/etc/camo/vision.env`, fuera del repo.

### Tus gatos (`/etc/camo/cats.json`)

Los nombres, colores y fotos de tus gatos no van en el repo: `camo-server` y `camo-vision` los leen de `CAMO_CATS_PATH` (por defecto `/etc/camo/cats.json`). Parte de [deploy/arch/cats.example.json](deploy/arch/cats.example.json):

```sh
sudo install -d -m 755 /etc/camo /var/lib/camo/cats
sudo install -m 644 deploy/arch/cats.example.json /etc/camo/cats.json   # edita nombres, colores y rutas
sudo install -m 644 luna.png milo.png /var/lib/camo/cats/
```

- `profile`: `orange` o `grey`. El detector distingue a los gatos por el color del pelaje, así que admite **un gato por perfil** (dos gatos en total). Otros colores se reportan como `gato` genérico.
- `photo` (opcional): avatar en `/view` y referencia que se manda al VLM.
- Sin el archivo, todo se reporta como `gato` genérico.

Lo propio de tu equipo (usuario, uid de PipeWire, cámara local) va en `/etc/camo/server.env` ([ejemplo](deploy/arch/server.env.example)) y en un drop-in con `sudo systemctl edit camo-server` para `User=`.

Tests:
```sh
cd vision
python3 -m unittest discover -s tests
```

### Presencia: camo-vision solo cuando no estás en casa

`vision/presence.py` hace `arping` cada 30 s a la MAC del iPhone en la LAN. Si respondió en los últimos 10 min, detiene `camo-vision`; si no, lo arranca. Sin respuesta desde el arranque, o si el sondeo falla, la detección queda activa. Al detener `camo-presence`, vuelve a arrancar `camo-vision`.

Instalación en Arch (corre como root: `arping` necesita `CAP_NET_RAW` y controla una unit de sistema):
```sh
sudo install -m 644 vision/presence.py /opt/camo-vision/presence.py
sudo install -m 600 deploy/arch/presence.env.example /etc/camo/presence.env   # edita la MAC y la IP
sudo install -m 644 deploy/arch/camo-presence.service /etc/systemd/system/camo-presence.service
sudo systemctl daemon-reload
sudo systemctl enable --now camo-presence
journalctl -u camo-presence -f
```
En el iPhone, deja la "Dirección Wi-Fi privada" de la red de casa en **Fija**, y de preferencia reserva su IP en el router (`CAMO_PRESENCE_IP`).

---

## 7. Reglas para agentes

El repo está pensado para trabajar con agentes de código, y [AGENTS.md](AGENTS.md) define cómo aprenden de sus errores:

1. Cada corrección que el usuario le hace a un agente se registra en `docs/agents/errors/` (desde `_template.md`), con cuántas veces pasó y en qué fechas.
2. Cuando un error se repite (`veces >= 2`), no se agrega otra línea a `AGENTS.md`: se crea una regla de lint ejecutable en `lint/rules/` (ast-grep) que lo bloquea, o se descarta con un motivo.
3. El hook `pre-commit` corre `scripts/agent-check.sh`, que valida esos registros y después `scripts/lint.sh` (ast-grep, `go vet`, `golangci-lint`). Actívalo con `git config core.hooksPath .githooks`.

Así `AGENTS.md` queda corto y las reglas se cumplen solas, en vez de depender de que el agente las lea.

---

## 8. Licencia

[MIT](LICENSE).
