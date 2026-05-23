import 'dart:async';
import 'dart:typed_data';

import 'package:path_provider/path_provider.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:record/record.dart';

/// Handles microphone recording for both file-upload and streaming modes.
class AudioService {
  final AudioRecorder _recorder = AudioRecorder();
  StreamController<Uint8List>? _pcmController;
  StreamSubscription<Uint8List>? _pcmSub;

  // ------------------------------------------------------------------
  // Permissions
  // ------------------------------------------------------------------

  Future<bool> requestPermission() async {
    final status = await Permission.microphone.request();
    return status == PermissionStatus.granted;
  }

  Future<bool> hasPermission() => Permission.microphone.isGranted;

  // ------------------------------------------------------------------
  // File recording (for POST /identify)
  // Returns the path of the saved audio file.
  // ------------------------------------------------------------------

  Future<String> recordToFile({Duration maxDuration = const Duration(seconds: 15)}) async {
    final dir = await getTemporaryDirectory();
    final path = '${dir.path}/birdid_${DateTime.now().millisecondsSinceEpoch}.m4a';

    await _recorder.start(
      const RecordConfig(
        encoder: AudioEncoder.aacLc,
        sampleRate: 44100,
        numChannels: 1,
        bitRate: 96000,
      ),
      path: path,
    );

    await Future.delayed(maxDuration);
    await _recorder.stop();
    return path;
  }

  Future<void> stopFileRecording() => _recorder.stop();

  // ------------------------------------------------------------------
  // PCM streaming (for WebSocket /stream)
  // Yields Float32 bytes at 48 kHz mono.
  // ------------------------------------------------------------------

  Stream<Uint8List> startPcmStream() {
    _pcmController = StreamController<Uint8List>.broadcast();

    _recorder
        .startStream(
      const RecordConfig(
        encoder: AudioEncoder.pcm16bits,
        sampleRate: 48000,
        numChannels: 1,
      ),
    )
        .then((rawStream) {
      _pcmSub = rawStream.listen((int16Bytes) {
        final float32 = _int16ToFloat32(int16Bytes);
        if (!(_pcmController?.isClosed ?? true)) {
          _pcmController!.add(float32);
        }
      });
    });

    return _pcmController!.stream;
  }

  Future<void> stopPcmStream() async {
    await _pcmSub?.cancel();
    await _recorder.stop();
    await _pcmController?.close();
    _pcmController = null;
  }

  Future<bool> isRecording() => _recorder.isRecording();

  Future<void> dispose() async {
    await stopPcmStream();
    _recorder.dispose();
  }

  // ------------------------------------------------------------------
  // Convert int16 PCM → float32 PCM (server expects float32)
  // ------------------------------------------------------------------

  static Uint8List _int16ToFloat32(Uint8List int16Bytes) {
    final int16List = Int16List.view(int16Bytes.buffer);
    final float32List = Float32List(int16List.length);
    for (int i = 0; i < int16List.length; i++) {
      float32List[i] = int16List[i] / 32768.0;
    }
    return float32List.buffer.asUint8List();
  }
}
