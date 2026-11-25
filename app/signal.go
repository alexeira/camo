package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"camo/app/screen"
	"github.com/egoist/mygo"
)

type sdpPayload struct {
	Type string `json:"type"`
	SDP  string `json:"sdp"`
}

// Signal proxies HTTP WebRTC signaling through Go native sockets so the Android
// WebView (served on https://mygo.localhost/) is never blocked by mixed-content
// or cleartext HTTP restrictions on Tailscale/LAN.
type Signal struct {
	client *http.Client
}

func NewSignal(client *http.Client) *Signal {
	if client == nil {
		client = &http.Client{Timeout: 12 * time.Second}
	}
	return &Signal{client: client}
}

func (s *Signal) Publish(ctx context.Context, serverURL, cameraID, offerSDP string) (string, error) {
	base, err := normalizeServerURL(serverURL)
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(offerSDP) == "" {
		return "", errors.New("empty offer SDP")
	}
	cam := strings.TrimSpace(cameraID)
	if cam == "" {
		cam = "comedor"
	}

	body, err := json.Marshal(sdpPayload{Type: "offer", SDP: offerSDP})
	if err != nil {
		return "", err
	}

	endpoint := base + "/api/publish?cam=" + url.QueryEscape(cam)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := s.client.Do(req)
	if err != nil {
		return "", err
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(raw))
		if msg == "" {
			msg = resp.Status
		}
		return "", fmt.Errorf("server returned %d: %s", resp.StatusCode, msg)
	}

	var answer sdpPayload
	if err := json.Unmarshal(raw, &answer); err != nil {
		return "", fmt.Errorf("invalid server SDP answer: %w", err)
	}
	if strings.TrimSpace(answer.SDP) == "" {
		return "", errors.New("server returned empty SDP answer")
	}
	return answer.SDP, nil
}

func (s *Signal) Health(ctx context.Context, serverURL string) (string, error) {
	base, err := normalizeServerURL(serverURL)
	if err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/api/status", nil)
	if err != nil {
		return "", err
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return "", err
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("server returned %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return string(raw), nil
}

func normalizeServerURL(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", errors.New("server URL is required")
	}
	if !strings.Contains(trimmed, "://") {
		trimmed = "http://" + trimmed
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return "", fmt.Errorf("invalid server URL: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("unsupported URL scheme %q", u.Scheme)
	}
	if u.Host == "" {
		return "", errors.New("server host is required")
	}
	u.Path = strings.TrimRight(u.Path, "/")
	u.RawQuery = ""
	u.Fragment = ""
	return strings.TrimRight(u.String(), "/"), nil
}

type PowerControl struct {
	mu           sync.Mutex
	releaseAwake func()
}

func (p *PowerControl) SetStreaming(ctx context.Context, active bool) error {
	p.mu.Lock()
	release := p.releaseAwake
	if active {
		if release == nil {
			p.releaseAwake = mygo.Power.KeepAwake("Camo streaming", true)
		}
		p.mu.Unlock()
		return screen.SetKeepScreenOn(ctx, true)
	}
	p.releaseAwake = nil
	p.mu.Unlock()

	if release != nil {
		release()
	}
	mygo.SystemBars.SetHidden(false)
	_ = screen.SetKeepScreenOn(ctx, false)
	return screen.SetBrightness(ctx, -1)
}

func (p *PowerControl) SetDimmed(ctx context.Context, dimmed bool) error {
	mygo.SystemBars.SetHidden(dimmed)
	if dimmed {
		_ = screen.SetKeepScreenOn(ctx, true)
		return screen.SetBrightness(ctx, 0.01)
	}
	return screen.SetBrightness(ctx, -1)
}
