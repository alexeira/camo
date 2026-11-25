package vision

import "bytes"

const (
	nalTypeMask = 0x1F
	nalTypeIDR  = 5
	nalTypeSPS  = 7
	nalTypePPS  = 8
	nalTypeFUA  = 28
	fuStartBit  = 0x80
)

var startCode = []byte{0x00, 0x00, 0x00, 0x01}

// ExtractAnnexBNALUs splits an Annex-B byte stream (3- or 4-byte start codes)
// into NAL units without start codes. pion's H264Packet.Unmarshal emits one
// 4-byte start code per NAL unit, so SPS, PPS and IDR arrive as separate items
// even when they traveled in a single STAP-A packet.
func ExtractAnnexBNALUs(data []byte) [][]byte {
	var nalus [][]byte
	prev := -1
	for i := 0; i+3 <= len(data); {
		if data[i] != 0 || data[i+1] != 0 || data[i+2] != 1 {
			i++
			continue
		}
		if prev >= 0 {
			nalus = appendNALU(nalus, data[prev:i])
		}
		prev = i + 3
		i += 3
	}
	if prev >= 0 {
		nalus = appendNALU(nalus, data[prev:])
	}
	return nalus
}

func appendNALU(nalus [][]byte, nalu []byte) [][]byte {
	nalu = bytes.TrimRight(nalu, "\x00")
	if len(nalu) == 0 {
		return nalus
	}
	return append(nalus, nalu)
}

func naluType(nalu []byte) byte {
	return nalu[0] & nalTypeMask
}

func appendAnnexB(dst, nalu []byte) []byte {
	dst = append(dst, startCode...)
	return append(dst, nalu...)
}
