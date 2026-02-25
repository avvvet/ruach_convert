// alffa_convert.go
// Converts ALFFA Amharic dataset to Whisper fine-tuning format
//
// Usage:
//   go run alffa_convert.go --alffa /path/to/ALFFA/train --out /path/to/stt/dataset/data/train
//   go run alffa_convert.go --alffa /path/to/ALFFA/test  --out /path/to/stt/dataset/data/test
//
// Input structure:
//   train/
//   ├── wav/        <- tr_1996_tr20097.wav ...
//   └── text        <- tr_1996_tr20097 ደርግ ተቃዋሚ ያ ላቸውን ገድ ሏል
//
// Output structure:
//   dataset/data/train/
//   ├── audio/      <- copied wav files
//   └── metadata.csv

package main

import (
	"bufio"
	"encoding/binary"
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"unicode"
)

var (
	alflaDir = flag.String("alffa", "", "Path to ALFFA split dir (e.g. .../AMHARIC/data/train)")
	outDir   = flag.String("out", "", "Output dir (e.g. .../stt/dataset/data/train)")
	maxDur   = flag.Float64("maxdur", 10.0, "Max clip duration in seconds (0 = no limit)")
)

// WAV duration from header
type wavHeader struct {
	ChunkID       [4]byte
	ChunkSize     uint32
	Format        [4]byte
	Subchunk1ID   [4]byte
	Subchunk1Size uint32
	AudioFormat   uint16
	NumChannels   uint16
	SampleRate    uint32
	ByteRate      uint32
	BlockAlign    uint16
	BitsPerSample uint16
	Subchunk2ID   [4]byte
	Subchunk2Size uint32
}

func wavDuration(path string) (float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()

	var h wavHeader
	if err := binary.Read(f, binary.LittleEndian, &h); err != nil {
		return 0, err
	}

	bytesPerSample := h.BitsPerSample / 8
	if bytesPerSample == 0 || h.SampleRate == 0 || h.NumChannels == 0 {
		return 0, fmt.Errorf("invalid wav header")
	}

	totalSamples := h.Subchunk2Size / uint32(bytesPerSample) / uint32(h.NumChannels)
	return float64(totalSamples) / float64(h.SampleRate), nil
}

// Ethiopic unicode ranges
func isEthiopic(r rune) bool {
	return (r >= 0x1200 && r <= 0x137F) ||
		(r >= 0x1380 && r <= 0x139F) ||
		(r >= 0x2D80 && r <= 0x2DDF)
}

// Check transcription contains only Ethiopic script
func isPureEthiopic(s string) bool {
	for _, r := range s {
		if unicode.IsSpace(r) || unicode.IsPunct(r) {
			continue
		}
		if !isEthiopic(r) {
			return false
		}
	}
	return true
}

func cleanText(s string) string {
	return strings.Join(strings.Fields(strings.TrimSpace(s)), " ")
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()

	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()

	_, err = io.Copy(out, in)
	return err
}

func main() {
	flag.Parse()

	if *alflaDir == "" || *outDir == "" {
		fmt.Println("Usage:")
		fmt.Println("  go run alffa_convert.go --alffa <alffa_split_dir> --out <output_dir> [--maxdur 10.0]")
		fmt.Println()
		fmt.Println("Example:")
		fmt.Println("  go run alffa_convert.go \\")
		fmt.Println("    --alffa /var/repo/ALFFA_PUBLIC/ASR/AMHARIC/data/train \\")
		fmt.Println("    --out   /var/repo/stt/dataset/data/train \\")
		fmt.Println("    --maxdur 10.0")
		os.Exit(1)
	}

	wavDir := filepath.Join(*alflaDir, "wav")
	textFile := filepath.Join(*alflaDir, "text")
	outAudioDir := filepath.Join(*outDir, "audio")
	metaPath := filepath.Join(*outDir, "metadata.csv")

	fmt.Printf("ALFFA dir : %s\n", *alflaDir)
	fmt.Printf("Output dir: %s\n", *outDir)
	fmt.Printf("Max dur   : %.1fs\n", *maxDur)
	fmt.Println()

	// Create output dirs
	if err := os.MkdirAll(outAudioDir, 0755); err != nil {
		log.Fatalf("Failed to create output dir: %v", err)
	}

	// Parse text file
	textMap := make(map[string]string)
	f, err := os.Open(textFile)
	if err != nil {
		log.Fatalf("Failed to open text file: %v", err)
	}
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		parts := strings.SplitN(line, " ", 2)
		if len(parts) != 2 {
			continue
		}
		text := cleanText(parts[1])
		if text != "" {
			textMap[parts[0]] = text
		}
	}
	f.Close()
	fmt.Printf("Loaded %d transcriptions\n", len(textMap))

	// Create metadata.csv
	metaFile, err := os.Create(metaPath)
	if err != nil {
		log.Fatalf("Failed to create metadata.csv: %v", err)
	}
	defer metaFile.Close()

	writer := csv.NewWriter(metaFile)
	defer writer.Flush()
	writer.Write([]string{"file_name", "transcription", "duration", "speaker"})

	// Stats
	total, written := 0, 0
	skippedNoText, skippedNoWav := 0, 0
	skippedDuration, skippedScript := 0, 0

	// Walk wav directory
	entries, err := os.ReadDir(wavDir)
	if err != nil {
		log.Fatalf("Failed to read wav dir: %v", err)
	}

	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".wav") {
			continue
		}
		total++

		uttID := strings.TrimSuffix(entry.Name(), ".wav")

		// Check transcription exists
		text, ok := textMap[uttID]
		if !ok {
			skippedNoText++
			continue
		}

		// Validate Ethiopic script
		if !isPureEthiopic(text) {
			skippedScript++
			continue
		}

		// Get duration
		wavPath := filepath.Join(wavDir, entry.Name())
		dur, err := wavDuration(wavPath)
		if err != nil {
			skippedNoWav++
			continue
		}

		// Filter by max duration
		if *maxDur > 0 && dur > *maxDur {
			skippedDuration++
			continue
		}

		// Copy wav file
		if err := copyFile(wavPath, filepath.Join(outAudioDir, entry.Name())); err != nil {
			log.Printf("Warning: could not copy %s: %v", wavPath, err)
			continue
		}

		// Write metadata row
		writer.Write([]string{
			"audio/" + entry.Name(),
			text,
			fmt.Sprintf("%.2f", dur),
			"SPK01",
		})
		written++

		if written%500 == 0 {
			fmt.Printf("  Processed %d files...\n", written)
		}
	}

	fmt.Println()
	fmt.Println("─────────────────────────────")
	fmt.Printf("Total wav files  : %d\n", total)
	fmt.Printf("Written          : %d\n", written)
	fmt.Printf("Skipped no text  : %d\n", skippedNoText)
	fmt.Printf("Skipped no wav   : %d\n", skippedNoWav)
	fmt.Printf("Skipped duration : %d (> %.1fs)\n", skippedDuration, *maxDur)
	fmt.Printf("Skipped script   : %d (non-Ethiopic)\n", skippedScript)
	fmt.Println("─────────────────────────────")
	fmt.Println("Done.")
}
