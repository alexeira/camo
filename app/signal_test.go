package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestSignalPublishAndHealth(t *testing.T) {
	var gotCam string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/publish":
			if r.Method != http.MethodPost {
				t.Fatalf("expected POST, got %s", r.Method)
			}
			gotCam = r.URL.Query().Get("cam")
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"type":"answer","sdp":"v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\n"}`))
		case "/api/status":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"online":false,"viewers":0,"cameras":[]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	sig := NewSignal(srv.Client())
	hostOnly := strings.TrimPrefix(srv.URL, "http://")

	sdp, err := sig.Publish(context.Background(), hostOnly+"/", "", "v=0\r\n")
	if err != nil {
		t.Fatalf("Publish failed: %v", err)
	}
	if gotCam != "comedor" {
		t.Fatalf("expected default cam=comedor query param, got %q", gotCam)
	}
	if !strings.Contains(sdp, "v=0") {
		t.Fatalf("unexpected answer SDP: %q", sdp)
	}

	status, err := sig.Health(context.Background(), srv.URL)
	if err != nil {
		t.Fatalf("Health failed: %v", err)
	}
	if !strings.Contains(status, `"online":false`) {
		t.Fatalf("unexpected status JSON: %q", status)
	}
}

func TestSignalPublishErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "bad offer", http.StatusBadRequest)
	}))
	defer srv.Close()

	sig := NewSignal(srv.Client())

	if _, err := sig.Publish(context.Background(), "", "comedor", "v=0"); err == nil {
		t.Fatal("expected error for empty URL")
	}
	if _, err := sig.Publish(context.Background(), "ftp://127.0.0.1:8080", "comedor", "v=0"); err == nil {
		t.Fatal("expected error for unsupported scheme")
	}
	if _, err := sig.Publish(context.Background(), srv.URL, "comedor", ""); err == nil {
		t.Fatal("expected error for empty offer SDP")
	}
	if _, err := sig.Publish(context.Background(), srv.URL, "comedor", "v=0"); err == nil {
		t.Fatal("expected error when server responds 400")
	}
}
