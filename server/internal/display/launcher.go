package display

import (
	"context"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"camo/server/internal/relay"
)

const (
	niriTimeout    = 3 * time.Second
	terminateGrace = 2 * time.Second
	killGrace      = 2 * time.Second
)

type Config struct {
	Target         string
	DisplayURL     string
	BrowserBin     string
	NiriBin        string
	RuntimeDir     string
	WaylandDisplay string
	NiriSocket     string
}

func BuildBrowserArgs(displayURL, profileDir string) []string {
	return []string{
		"--app=" + displayURL,
		"--kiosk",
		"--start-fullscreen",
		"--ozone-platform=wayland",
		"--autoplay-policy=no-user-gesture-required",
		"--user-data-dir=" + profileDir,
		"--no-first-run",
		"--no-default-browser-check",
		"--disable-session-crashed-bubble",
		"--disable-infobars",
		"--disable-features=TranslateUI",
		"--class=camo-call",
	}
}

// ResolveRuntimeDir returns configured, else $XDG_RUNTIME_DIR, else /run/user/<uid>.
func ResolveRuntimeDir(configured string) string {
	if configured != "" {
		return configured
	}
	if dir := os.Getenv("XDG_RUNTIME_DIR"); dir != "" {
		return dir
	}
	return fmt.Sprintf("/run/user/%d", os.Getuid())
}

// DiscoverWaylandEnv fills in the Wayland display name and niri socket path
// from runtimeDir when they are not configured.
func DiscoverWaylandEnv(runtimeDir, configuredWayland, configuredNiri string) (waylandDisplay, niriSocket string) {
	runtimeDir = ResolveRuntimeDir(runtimeDir)
	waylandDisplay, niriSocket = configuredWayland, configuredNiri
	if waylandDisplay == "" {
		for _, path := range globSorted(filepath.Join(runtimeDir, "wayland-*")) {
			if !strings.HasSuffix(path, ".lock") {
				waylandDisplay = filepath.Base(path)
				break
			}
		}
	}
	if niriSocket == "" {
		if matches := globSorted(filepath.Join(runtimeDir, "niri.wayland-*.sock")); len(matches) > 0 {
			niriSocket = matches[0]
		}
	}
	return waylandDisplay, niriSocket
}

func globSorted(pattern string) []string {
	matches, err := filepath.Glob(pattern)
	if err != nil {
		return nil
	}
	sort.Strings(matches)
	return matches
}

type process struct {
	cmd        *exec.Cmd
	profileDir string
	done       chan struct{}
}

// Manager runs a fullscreen browser only while a call to its target is active.
type Manager struct {
	cfg    Config
	target string

	mu   sync.Mutex
	proc *process
}

func NewManager(cfg Config) *Manager {
	return &Manager{cfg: cfg, target: relay.NormalizeCameraID(cfg.Target)}
}

func (m *Manager) OnCallChange(target string, active, _, _ bool) {
	if relay.NormalizeCameraID(target) != m.target {
		return
	}
	if active {
		m.start()
		return
	}
	m.Close()
}

func (m *Manager) Close() {
	m.mu.Lock()
	proc := m.proc
	m.proc = nil
	m.mu.Unlock()
	if proc != nil {
		proc.stop()
	}
}

func (m *Manager) start() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.proc != nil {
		return
	}

	runtimeDir := ResolveRuntimeDir(m.cfg.RuntimeDir)
	wayland, niriSocket := DiscoverWaylandEnv(runtimeDir, m.cfg.WaylandDisplay, m.cfg.NiriSocket)
	env := append(os.Environ(),
		"XDG_RUNTIME_DIR="+runtimeDir,
		"WAYLAND_DISPLAY="+wayland,
		"NIRI_SOCKET="+niriSocket,
		"PULSE_SERVER=unix:"+filepath.Join(runtimeDir, "pulse", "native"),
	)
	m.powerOnMonitors(env)

	profileDir, err := os.MkdirTemp("", "camo-display-*")
	if err != nil {
		log.Printf("call display: create profile dir: %v", err)
		return
	}
	cmd := exec.Command(m.cfg.BrowserBin, BuildBrowserArgs(m.cfg.DisplayURL, profileDir)...)
	cmd.Env = env
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		log.Printf("call display: start %s: %v", m.cfg.BrowserBin, err)
		_ = os.RemoveAll(profileDir)
		return
	}

	proc := &process{cmd: cmd, profileDir: profileDir, done: make(chan struct{})}
	m.proc = proc
	log.Printf("call display: %s started for %q", m.cfg.BrowserBin, m.target)
	go m.reap(proc)
}

func (m *Manager) powerOnMonitors(env []string) {
	if m.cfg.NiriBin == "" {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), niriTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, m.cfg.NiriBin, "msg", "action", "power-on-monitors")
	cmd.Env = env
	if out, err := cmd.CombinedOutput(); err != nil {
		log.Printf("call display: power-on-monitors: %v (%s)", err, strings.TrimSpace(string(out)))
	}
}

func (m *Manager) reap(proc *process) {
	_ = proc.cmd.Wait()
	_ = os.RemoveAll(proc.profileDir)
	m.mu.Lock()
	if m.proc == proc {
		m.proc = nil
	}
	m.mu.Unlock()
	close(proc.done)
}

func (p *process) stop() {
	pgid := p.cmd.Process.Pid
	_ = syscall.Kill(-pgid, syscall.SIGTERM)
	if waitDone(p.done, terminateGrace) {
		return
	}
	_ = syscall.Kill(-pgid, syscall.SIGKILL)
	if !waitDone(p.done, killGrace) {
		log.Printf("call display: browser process group %d did not exit after SIGKILL", pgid)
	}
}

func waitDone(done <-chan struct{}, timeout time.Duration) bool {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-done:
		return true
	case <-timer.C:
		return false
	}
}
