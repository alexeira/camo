package vision

import (
	"bytes"
	"errors"
)

var (
	jpegSOI = []byte{0xFF, 0xD8}

	errJPEGIncomplete = errors.New("incomplete jpeg")
	errJPEGCorrupt    = errors.New("corrupt jpeg")
)

const (
	markerPrefix = 0xFF
	markerTEM    = 0x01
	markerRST0   = 0xD0
	markerRST7   = 0xD7
	markerSOI    = 0xD8
	markerEOI    = 0xD9
	markerSOS    = 0xDA
)

// ScanJPEGFrames is a bufio.SplitFunc that yields one complete JPEG per token
// from a concatenated stream. It walks the marker structure instead of looking
// for the first FF D9, so thumbnails inside APPn segments and FF D9 byte
// pairs in entropy-coded data cannot cut a frame short.
func ScanJPEGFrames(data []byte, atEOF bool) (int, []byte, error) {
	start := bytes.Index(data, jpegSOI)
	if start < 0 {
		return discardable(data), nil, nil
	}
	n, err := jpegFrameLen(data[start:])
	switch {
	case err == nil:
		return start + n, data[start : start+n], nil
	case errors.Is(err, errJPEGCorrupt):
		return start + len(jpegSOI), nil, nil
	case atEOF:
		return len(data), nil, nil
	default:
		return start, nil, nil
	}
}

func discardable(data []byte) int {
	if len(data) > 0 && data[len(data)-1] == markerPrefix {
		return len(data) - 1
	}
	return len(data)
}

func jpegFrameLen(b []byte) (int, error) {
	i := len(jpegSOI)
	for {
		if i+1 >= len(b) {
			return 0, errJPEGIncomplete
		}
		if b[i] != markerPrefix {
			return 0, errJPEGCorrupt
		}
		m := b[i+1]
		switch {
		case m == markerPrefix:
			i++
		case m == markerEOI:
			return i + 2, nil
		case m == markerTEM || (m >= markerRST0 && m <= markerRST7):
			i += 2
		case m == 0x00 || m == markerSOI:
			return 0, errJPEGCorrupt
		default:
			next, err := skipSegment(b, i)
			if err != nil {
				return 0, err
			}
			if m == markerSOS {
				if next, err = skipEntropyData(b, next); err != nil {
					return 0, err
				}
			}
			i = next
		}
	}
}

func skipSegment(b []byte, i int) (int, error) {
	if i+4 > len(b) {
		return 0, errJPEGIncomplete
	}
	length := int(b[i+2])<<8 | int(b[i+3])
	if length < 2 {
		return 0, errJPEGCorrupt
	}
	return i + 2 + length, nil
}

func skipEntropyData(b []byte, i int) (int, error) {
	for j := i; ; j++ {
		if j+1 >= len(b) {
			return 0, errJPEGIncomplete
		}
		if b[j] != markerPrefix {
			continue
		}
		switch n := b[j+1]; {
		case n == 0x00 || (n >= markerRST0 && n <= markerRST7):
			j++
		case n == markerPrefix:
		default:
			return j, nil
		}
	}
}
