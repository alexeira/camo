package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"camo/server/internal/display"
	"camo/server/internal/httpapi"
	"camo/server/internal/ingest"
	"camo/server/internal/relay"
	"camo/server/internal/vision"
)

func main() {
	addr := flag.String("addr", envOrDefault("CAMO_ADDR", ":8080"), "HTTP listen address")
	stun := flag.String("stun", os.Getenv("CAMO_STUN"), "comma-separated STUN URLs (optional)")
	udpPort := flag.Int("udp-port", envIntOrDefault("CAMO_UDP_PORT", 0), "fixed UDP port for WebRTC ICE mux (0 = ephemeral)")
	localCam := flag.String("local-cam", envOrDefault("CAMO_LOCAL_CAM", ""), "optional V4L2 camera spec, e.g. living:/dev/video0")
	localSize := flag.String("local-cam-size", envOrDefault("CAMO_LOCAL_CAM_SIZE", "1280x720"), "local camera capture resolution")
	localFPS := flag.Int("local-cam-fps", envIntOrDefault("CAMO_LOCAL_CAM_FPS", 18), "local camera capture FPS")
	localBitrate := flag.Int("local-cam-bitrate", envIntOrDefault("CAMO_LOCAL_CAM_BITRATE", 1000), "local camera bitrate in kbps")
	localFormat := flag.String("local-cam-format", envOrDefault("CAMO_LOCAL_CAM_FORMAT", ""), "optional V4L2 input format, e.g. mjpeg")
	localAudio := flag.String("local-audio", envOrDefault("CAMO_LOCAL_AUDIO", ""), "optional Pulse/PipeWire audio input for local camera, e.g. default")
	localAudioFormat := flag.String("local-audio-format", envOrDefault("CAMO_LOCAL_AUDIO_FORMAT", "pulse"), "local audio ffmpeg input format")
	localAudioBitrate := flag.Int("local-audio-bitrate", envIntOrDefault("CAMO_LOCAL_AUDIO_BITRATE", 48), "local audio Opus bitrate in kbps")
	callDisplayTarget := flag.String("call-display-target", envOrDefault("CAMO_CALL_DISPLAY_TARGET", ""), "camera ID whose calls open fullscreen on this host (empty = disabled)")
	callDisplayBrowser := flag.String("call-display-browser", envOrDefault("CAMO_CALL_DISPLAY_BROWSER", "brave"), "browser binary for the call display")
	callDisplayURL := flag.String("call-display-url", envOrDefault("CAMO_CALL_DISPLAY_URL", ""), "call display page URL (default derived from -addr)")
	snapshotFPS := flag.Float64("snapshot-fps", envFloatOrDefault("CAMO_SNAPSHOT_FPS", 1.0), "JPEG snapshots per second per H.264 camera (<= 0 disables)")
	detectionTTL := flag.Duration("detection-ttl", envDurationOrDefault("CAMO_DETECTION_TTL", 4*time.Second), "how long posted detections stay visible")
	flag.Parse()

	var stunURLs []string
	for _, raw := range strings.Split(*stun, ",") {
		if u := strings.TrimSpace(raw); u != "" {
			stunURLs = append(stunURLs, u)
		}
	}

	hub, err := relay.NewHub(relay.Config{STUNURLs: stunURLs, UDPPort: *udpPort})
	if err != nil {
		log.Fatalf("init relay hub: %v", err)
	}
	defer func() {
		_ = hub.Close()
	}()

	if target := strings.TrimSpace(*callDisplayTarget); target != "" {
		hub.SetVideoCallTarget(target)
		mgr := display.NewManager(display.Config{
			Target:     target,
			DisplayURL: callDisplayPageURL(*callDisplayURL, *addr, target),
			BrowserBin: *callDisplayBrowser,
			NiriBin:    "niri",
		})
		hub.SetCallListener(mgr.OnCallChange)
		defer mgr.Close()
	}

	var snapshots httpapi.SnapshotProvider
	if *snapshotFPS > 0 {
		snapTap := vision.NewSnapshotTap(vision.SnapshotConfig{
			FPS:             *snapshotFPS,
			RequestKeyframe: hub.RequestKeyframe,
		})
		hub.RegisterTap("vision-snapshot", snapTap)
		defer func() {
			_ = snapTap.Close()
		}()
		snapshots = snapTap
	}
	detections := vision.NewDetectionStore(*detectionTTL)

	zoneStore, err := vision.NewZoneStore(prepareStorePath(os.Getenv("CAMO_ZONES_PATH")))
	if err != nil {
		log.Printf("zones disabled: %v", err)
		zoneStore = nil
	}
	eventStore, err := vision.NewEventStore(prepareStorePath(os.Getenv("CAMO_EVENTS_PATH")), 0)
	if err != nil {
		log.Printf("events disabled: %v", err)
		eventStore = nil
	}
	mediaStore := newMediaStore()
	cats, err := vision.LoadCats(envOrDefault("CAMO_CATS_PATH", "/etc/camo/cats.json"))
	if err != nil {
		log.Fatalf("cats: %v", err)
	}
	if eventStore != nil {
		eventStore.SetCats(cats)
	}
	log.Printf("identified cats: %v", cats.IDs())

	runCtx, cancelRun := context.WithCancel(context.Background())
	defer cancelRun()

	if spec := strings.TrimSpace(*localCam); spec != "" {
		camID, device, parseErr := ingest.ParseLocalCamSpec(spec)
		if parseErr != nil {
			log.Fatalf("invalid -local-cam %q: %v", spec, parseErr)
		}
		cfg := ingest.V4L2Config{
			CameraID:         camID,
			Device:           device,
			VideoSize:        *localSize,
			FPS:              *localFPS,
			BitrateKbps:      *localBitrate,
			InputFormat:      *localFormat,
			AudioDevice:      *localAudio,
			AudioFormat:      *localAudioFormat,
			AudioBitrateKbps: *localAudioBitrate,
		}
		go func() {
			if runErr := ingest.RunV4L2(runCtx, hub, cfg); runErr != nil {
				log.Printf("local camera %s stopped: %v", camID, runErr)
			}
		}()
	}

	srv := &http.Server{
		Addr:              *addr,
		Handler:           httpapi.NewHandlerWithCats(hub, snapshots, detections, zoneStore, eventStore, mediaStore, cats),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		log.Fatalf("listen %s: %v", *addr, err)
	}

	logEndpoints(ln.Addr().String())

	errCh := make(chan error, 1)
	go func() {
		err := srv.Serve(ln)
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
			return
		}
		errCh <- nil
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	select {
	case err := <-errCh:
		if err != nil {
			log.Fatalf("http server: %v", err)
		}
	case sig := <-sigCh:
		log.Printf("stopping on signal %s", sig)
		cancelRun()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		_ = hub.Close()
		if err := <-errCh; err != nil {
			log.Printf("server shutdown error: %v", err)
		}
	}
}

func prepareStorePath(raw string) string {
	path := strings.TrimSpace(raw)
	if path == "" {
		return ""
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		log.Printf("create data dir for %s: %v", path, err)
	}
	return path
}

func newMediaStore() *vision.MediaStore {
	dir := strings.TrimSpace(os.Getenv("CAMO_MEDIA_DIR"))
	if dir == "" {
		return nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		log.Printf("media disabled: %v", err)
		return nil
	}
	maxAge, err := time.ParseDuration(envOrDefault("CAMO_MEDIA_MAX_AGE", "48h"))
	if err != nil {
		log.Printf("invalid CAMO_MEDIA_MAX_AGE, using 48h: %v", err)
		maxAge = 48 * time.Hour
	}
	maxMB := int64(envIntOrDefault("CAMO_MEDIA_MAX_MB", 300))
	return vision.NewMediaStore(dir, maxAge, maxMB<<20)
}

func envOrDefault(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func callDisplayPageURL(configured, listenAddr, target string) string {
	if u := strings.TrimSpace(configured); u != "" {
		return u
	}
	port := "8080"
	if _, p, err := net.SplitHostPort(listenAddr); err == nil && p != "" {
		port = p
	}
	return "http://127.0.0.1:" + port + "/display?target=" + url.QueryEscape(relay.NormalizeCameraID(target))
}

func envFloatOrDefault(key string, fallback float64) float64 {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return fallback
	}
	return f
}

func envDurationOrDefault(key string, fallback time.Duration) time.Duration {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	d, err := time.ParseDuration(v)
	if err != nil {
		return fallback
	}
	return d
}

func envIntOrDefault(key string, fallback int) int {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return fallback
	}
	return n
}

func logEndpoints(listenAddr string) {
	_, port, err := net.SplitHostPort(listenAddr)
	if err != nil {
		log.Printf("camo-server listening on %s", listenAddr)
		return
	}
	log.Printf("camo-server listening on %s", listenAddr)
	log.Printf("  [Local] view: http://localhost:%s/view | browser camera: http://localhost:%s/camera", port, port)

	_, tailscaleNet, _ := net.ParseCIDR("100.64.0.0/10")
	ifaces, err := net.Interfaces()
	if err != nil {
		return
	}
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, addr := range addrs {
			ipNet, ok := addr.(*net.IPNet)
			if !ok {
				continue
			}
			ip4 := ipNet.IP.To4()
			if ip4 == nil {
				continue
			}
			kind := "LAN"
			if tailscaleNet != nil && tailscaleNet.Contains(ip4) {
				kind = "Tailscale"
			}
			log.Printf("  [%s %s] http://%s:%s/view  (app URL: http://%s:%s)", kind, iface.Name, ip4.String(), port, ip4.String(), port)
		}
	}
}
