import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';

import '../models/prediction.dart';

class ApiService {
  final String baseUrl;
  final String wsUrl;

  ApiService({
    String? baseUrl,
  })  : baseUrl = baseUrl ?? const String.fromEnvironment(
              'API_URL',
              defaultValue: 'https://birdid-api.fly.dev',
            ),
        wsUrl = (baseUrl ?? const String.fromEnvironment(
              'API_URL',
              defaultValue: 'https://birdid-api.fly.dev',
            ))
            .replaceFirst('https://', 'wss://')
            .replaceFirst('http://', 'ws://');

  // ------------------------------------------------------------------
  // REST /identify
  // ------------------------------------------------------------------

  Future<IdentifyResult> identify(
    File audioFile, {
    double? lat,
    double? lng,
    bool enrich = true,
  }) async {
    final uri = Uri.parse('$baseUrl/identify').replace(queryParameters: {
      'enrich': enrich.toString(),
      if (lat != null) 'lat': lat.toStringAsFixed(6),
      if (lng != null) 'lng': lng.toStringAsFixed(6),
    });

    final request = http.MultipartRequest('POST', uri)
      ..files.add(await http.MultipartFile.fromPath('file', audioFile.path));

    final streamed = await request.send().timeout(const Duration(seconds: 30));
    final body = await streamed.stream.bytesToString();

    if (streamed.statusCode != 200) {
      final err = _parseError(body);
      throw ApiException(streamed.statusCode, err);
    }

    return IdentifyResult.fromJson(jsonDecode(body) as Map<String, dynamic>);
  }

  // ------------------------------------------------------------------
  // WebSocket /stream
  // ------------------------------------------------------------------

  StreamSubscription<StreamPrediction> openStream({
    required Stream<Uint8List> audioChunks,
    required void Function(StreamPrediction) onPrediction,
    void Function(Object error)? onError,
    void Function()? onDone,
  }) {
    final channel = WebSocketChannel.connect(Uri.parse('$wsUrl/stream'));

    // Forward audio chunks to WebSocket
    final chunkSub = audioChunks.listen(
      (chunk) => channel.sink.add(chunk),
      onDone: () => channel.sink.add('close'),
    );

    // Keepalive ping every 10s
    Timer? ping;
    ping = Timer.periodic(const Duration(seconds: 10), (_) {
      channel.sink.add('ping');
    });

    final streamSub = channel.stream.listen(
      (data) {
        if (data is String) {
          if (data == 'pong') return;
          try {
            final json = jsonDecode(data) as Map<String, dynamic>;
            if (json.containsKey('error')) {
              onError?.call(ApiException(0, json['detail']?.toString() ?? json['error']));
              return;
            }
            onPrediction(StreamPrediction.fromJson(json));
          } catch (_) {}
        }
      },
      onError: (Object e) {
        ping?.cancel();
        chunkSub.cancel();
        onError?.call(e);
      },
      onDone: () {
        ping?.cancel();
        chunkSub.cancel();
        onDone?.call();
      },
    );

    return streamSub;
  }

  // ------------------------------------------------------------------
  // POST /corrections
  // ------------------------------------------------------------------

  Future<void> submitCorrection({
    required String predictedSpecies,
    String? correctSpecies,
    double? confidence,
    String? sessionId,
    double? lat,
    double? lng,
  }) async {
    final resp = await http
        .post(
          Uri.parse('$baseUrl/corrections'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'predicted_species': predictedSpecies,
            if (correctSpecies != null) 'correct_species': correctSpecies,
            if (confidence != null) 'confidence': confidence,
            if (sessionId != null) 'session_id': sessionId,
            if (lat != null) 'lat': lat,
            if (lng != null) 'lng': lng,
            'app_version': '1.0.0',
          }),
        )
        .timeout(const Duration(seconds: 10));

    if (resp.statusCode != 200) {
      throw ApiException(resp.statusCode, _parseError(resp.body));
    }
  }

  // ------------------------------------------------------------------

  String _parseError(String body) {
    try {
      final json = jsonDecode(body) as Map<String, dynamic>;
      return json['detail']?.toString() ?? json['error']?.toString() ?? body;
    } catch (_) {
      return body;
    }
  }
}

class ApiException implements Exception {
  final int statusCode;
  final String message;

  const ApiException(this.statusCode, this.message);

  @override
  String toString() => statusCode > 0
      ? 'API error $statusCode: $message'
      : 'Network error: $message';
}
