package httpapi

import (
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"camo/server/internal/httpapi/web"
	"camo/server/internal/relay"
	"camo/server/internal/vision"
	"github.com/pion/webrtc/v4"
)

const (
	maxSignalingBodyBytes  = 1 << 20
	maxDetectionsBodyBytes = 64 << 10
	maxZonesBodyBytes      = 64 << 10
	maxEventBodyBytes      = 16 << 10
	maxMediaBodyBytes      = 5 << 20
)

type SnapshotProvider interface {
	Latest(cameraID string) (vision.Snapshot, bool)
}

func NewHandler(hub *relay.Hub) http.Handler {
	return NewHandlerWithVision(hub, nil, nil)
}

func NewHandlerWithVision(hub *relay.Hub, snapshots SnapshotProvider, detections *vision.DetectionStore) http.Handler {
	return NewHandlerWithActivity(hub, snapshots, detections, nil, nil)
}

func NewHandlerWithActivity(
	hub *relay.Hub,
	snapshots SnapshotProvider,
	detections *vision.DetectionStore,
	zones *vision.ZoneStore,
	events *vision.EventStore,
) http.Handler {
	return NewHandlerWithMedia(hub, snapshots, detections, zones, events, nil)
}

func NewHandlerWithMedia(
	hub *relay.Hub,
	snapshots SnapshotProvider,
	detections *vision.DetectionStore,
	zones *vision.ZoneStore,
	events *vision.EventStore,
	media *vision.MediaStore,
) http.Handler {
	return NewHandlerWithCats(hub, snapshots, detections, zones, events, media, nil)
}

type catView struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Color  string `json:"color,omitempty"`
	Avatar string `json:"avatar,omitempty"`
}

func NewHandlerWithCats(
	hub *relay.Hub,
	snapshots SnapshotProvider,
	detections *vision.DetectionStore,
	zones *vision.ZoneStore,
	events *vision.EventStore,
	media *vision.MediaStore,
	cats *vision.CatRegistry,
) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/view", http.StatusFound)
	})

	mux.HandleFunc("GET /view", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(web.ViewHTML)
	})

	mux.HandleFunc("GET /api/cats", func(w http.ResponseWriter, _ *http.Request) {
		list := make([]catView, 0, len(cats.IDs()))
		for _, c := range cats.List() {
			view := catView{ID: c.ID, Name: c.Name, Color: c.Color}
			if c.Photo != "" {
				view.Avatar = "/api/cats/" + c.ID + "/photo"
			}
			list = append(list, view)
		}
		writeJSON(w, http.StatusOK, map[string]any{"cats": list})
	})

	mux.HandleFunc("GET /api/cats/{id}/photo", func(w http.ResponseWriter, r *http.Request) {
		c, ok := cats.Get(r.PathValue("id"))
		if !ok || c.Photo == "" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Cache-Control", "public, max-age=3600")
		http.ServeFile(w, r, c.Photo)
	})

	mux.HandleFunc("GET /camera", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(web.CameraHTML)
	})

	mux.HandleFunc("GET /display", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(web.DisplayHTML)
	})

	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, hub.Status())
	})

	mux.HandleFunc("POST /api/publish", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		camID := r.URL.Query().Get("cam")
		answer, err := hub.HandlePublish(r.Context(), camID, offer)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/view", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		camID := r.URL.Query().Get("cam")
		answer, err := hub.HandleView(r.Context(), camID, offer)
		if err != nil {
			if errors.Is(err, relay.ErrOffline) {
				writeError(w, http.StatusServiceUnavailable, err.Error())
				return
			}
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/call/publish", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		answer, err := hub.HandleCallPublish(r.Context(), r.URL.Query().Get("target"), offer)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/call/view", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		answer, err := hub.HandleCallView(r.Context(), r.URL.Query().Get("target"), offer)
		if err != nil {
			if errors.Is(err, relay.ErrOffline) {
				writeError(w, http.StatusServiceUnavailable, err.Error())
				return
			}
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/call/stop", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]bool{"stopped": hub.StopCall(r.URL.Query().Get("target"))})
	})

	mux.HandleFunc("GET /api/call/status", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, hub.CallStatuses())
	})

	mux.HandleFunc("GET /api/snapshot", func(w http.ResponseWriter, r *http.Request) {
		if snapshots == nil {
			writeError(w, http.StatusNotFound, "snapshots disabled")
			return
		}
		snap, ok := snapshots.Latest(relay.NormalizeCameraID(r.URL.Query().Get("cam")))
		if !ok {
			writeError(w, http.StatusServiceUnavailable, "no snapshot available")
			return
		}
		w.Header().Set("Content-Type", "image/jpeg")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Camo-Timestamp", snap.UpdatedAt.UTC().Format(time.RFC3339Nano))
		_, _ = w.Write(snap.JPEG)
	})

	mux.HandleFunc("POST /api/detections", func(w http.ResponseWriter, r *http.Request) {
		if detections == nil {
			writeError(w, http.StatusNotFound, "detections disabled")
			return
		}
		var body struct {
			Boxes []vision.Box `json:"boxes"`
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxDetectionsBodyBytes)
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeError(w, http.StatusBadRequest, "invalid JSON detections")
			return
		}
		camID := r.URL.Query().Get("cam")
		detections.Update(camID, body.Boxes)
		stored, _ := detections.Get(camID)
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "count": len(stored.Boxes)})
	})

	mux.HandleFunc("GET /api/detections", func(w http.ResponseWriter, r *http.Request) {
		cameras := map[string]vision.CameraDetections{}
		if detections != nil {
			if cam := r.URL.Query().Get("cam"); cam != "" {
				if entry, ok := detections.Get(cam); ok {
					cameras[entry.CameraID] = entry
				}
			} else {
				cameras = detections.All()
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{"cameras": cameras})
	})

	mux.HandleFunc("GET /api/zones", func(w http.ResponseWriter, r *http.Request) {
		if zones == nil {
			writeError(w, http.StatusNotFound, "zones disabled")
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"zones": zones.List(r.URL.Query().Get("cam"))})
	})

	mux.HandleFunc("PUT /api/zones", func(w http.ResponseWriter, r *http.Request) {
		if zones == nil {
			writeError(w, http.StatusNotFound, "zones disabled")
			return
		}
		camID := strings.TrimSpace(r.URL.Query().Get("cam"))
		if camID == "" {
			writeError(w, http.StatusBadRequest, "cam is required")
			return
		}
		var body struct {
			Zones []vision.Zone `json:"zones"`
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxZonesBodyBytes)
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeError(w, http.StatusBadRequest, "invalid JSON zones")
			return
		}
		saved, err := zones.ReplaceCamera(camID, body.Zones)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"zones": saved})
	})

	mux.HandleFunc("GET /api/events", func(w http.ResponseWriter, r *http.Request) {
		if events == nil {
			writeError(w, http.StatusNotFound, "events disabled")
			return
		}
		limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
		list, lastSeen := events.List(r.URL.Query().Get("cat"), limit)
		writeJSON(w, http.StatusOK, map[string]any{"events": list, "lastSeen": lastSeen})
	})

	mux.HandleFunc("POST /api/events", func(w http.ResponseWriter, r *http.Request) {
		if events == nil {
			writeError(w, http.StatusNotFound, "events disabled")
			return
		}
		var ev vision.Event
		r.Body = http.MaxBytesReader(w, r.Body, maxEventBodyBytes)
		if err := json.NewDecoder(r.Body).Decode(&ev); err != nil {
			writeError(w, http.StatusBadRequest, "invalid JSON event")
			return
		}
		created, err := events.Add(ev)
		if errors.Is(err, vision.ErrEmptyEventText) {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if err != nil {
			log.Printf("persist event: %v", err)
		}
		writeJSON(w, http.StatusOK, created)
	})

	mux.HandleFunc("POST /api/media", func(w http.ResponseWriter, r *http.Request) {
		if media == nil {
			writeError(w, http.StatusNotFound, "media disabled")
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxMediaBodyBytes)
		data, err := io.ReadAll(r.Body)
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid or oversized body")
			return
		}
		name, err := media.Save(r.URL.Query().Get("prefix"), data)
		if errors.Is(err, vision.ErrInvalidMedia) {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if err != nil {
			log.Printf("save media: %v", err)
			writeError(w, http.StatusInternalServerError, "could not save media")
			return
		}
		writeJSON(w, http.StatusCreated, map[string]any{"name": name, "url": "/api/media/" + name, "bytes": len(data)})
	})

	mux.HandleFunc("GET /api/media/{name}", func(w http.ResponseWriter, r *http.Request) {
		if media == nil {
			writeError(w, http.StatusNotFound, "media disabled")
			return
		}
		data, err := media.ReadFile(r.PathValue("name"))
		if errors.Is(err, vision.ErrInvalidMediaName) {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if errors.Is(err, os.ErrNotExist) {
			writeError(w, http.StatusNotFound, "media not found")
			return
		}
		if err != nil {
			log.Printf("read media: %v", err)
			writeError(w, http.StatusInternalServerError, "could not read media")
			return
		}
		w.Header().Set("Content-Type", "image/webp")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Cache-Control", "public, max-age=86400, immutable")
		_, _ = w.Write(data)
	})

	return withCORS(mux)
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
			if r.Method == http.MethodOptions {
				w.WriteHeader(http.StatusNoContent)
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

func decodeOffer(w http.ResponseWriter, r *http.Request) (webrtc.SessionDescription, error) {
	r.Body = http.MaxBytesReader(w, r.Body, maxSignalingBodyBytes)
	defer func() {
		_ = r.Body.Close()
	}()

	var offer webrtc.SessionDescription
	if err := json.NewDecoder(r.Body).Decode(&offer); err != nil {
		return webrtc.SessionDescription{}, errors.New("invalid JSON offer")
	}
	if offer.Type != webrtc.SDPTypeOffer || strings.TrimSpace(offer.SDP) == "" {
		return webrtc.SessionDescription{}, errors.New("offer must have type 'offer' and non-empty sdp")
	}
	return offer, nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
