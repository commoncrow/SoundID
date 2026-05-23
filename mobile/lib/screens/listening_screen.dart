import 'dart:async';

import 'package:flutter/material.dart';

import '../models/prediction.dart';
import '../services/api_service.dart';
import '../services/audio_service.dart';
import '../widgets/prediction_card.dart';
import 'results_screen.dart';

class ListeningScreen extends StatefulWidget {
  final AudioService audioService;
  final ApiService apiService;

  const ListeningScreen({
    super.key,
    required this.audioService,
    required this.apiService,
  });

  @override
  State<ListeningScreen> createState() => _ListeningScreenState();
}

class _ListeningScreenState extends State<ListeningScreen>
    with TickerProviderStateMixin {
  bool _isListening = false;
  String? _error;
  final List<StreamPrediction> _history = [];
  StreamSubscription? _streamSub;

  late final AnimationController _pulseCtrl = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 900),
  )..repeat(reverse: true);

  late final Animation<double> _pulseAnim = Tween(begin: 1.0, end: 1.25)
      .animate(CurvedAnimation(parent: _pulseCtrl, curve: Curves.easeInOut));

  // Best predictions aggregated across the session
  List<Prediction> get _bestPredictions {
    if (_history.isEmpty) return [];
    final scores = <String, double>{};
    final names = <String, String?>{};
    for (final chunk in _history) {
      for (final p in chunk.predictions) {
        scores[p.species] = (scores[p.species] ?? 0) + p.confidence;
        names[p.species] ??= p.commonName;
      }
    }
    final sorted = scores.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    return sorted.take(5).toList().asMap().entries.map((e) {
      final totalConf = e.value.value / _history.length;
      return Prediction(
        species: e.value.key,
        commonName: names[e.value.key],
        confidence: totalConf.clamp(0.0, 1.0),
        rank: e.key + 1,
      );
    }).toList();
  }

  @override
  void dispose() {
    _pulseCtrl.dispose();
    _streamSub?.cancel();
    widget.audioService.stopPcmStream();
    super.dispose();
  }

  Future<void> _toggleListening() async {
    if (_isListening) {
      await _stopListening();
    } else {
      await _startListening();
    }
  }

  Future<void> _startListening() async {
    setState(() {
      _isListening = true;
      _error = null;
    });
    _pulseCtrl.repeat(reverse: true);

    final pcmStream = widget.audioService.startPcmStream();
    _streamSub = widget.apiService.openStream(
      audioChunks: pcmStream,
      onPrediction: (pred) {
        if (pred.predictions.isNotEmpty && pred.segmentsProcessed > 0) {
          setState(() => _history.add(pred));
        }
      },
      onError: (err) {
        setState(() {
          _error = err.toString();
          _isListening = false;
        });
        _pulseCtrl.stop();
      },
      onDone: () {
        setState(() => _isListening = false);
        _pulseCtrl.stop();
      },
    );
  }

  Future<void> _stopListening() async {
    await widget.audioService.stopPcmStream();
    await _streamSub?.cancel();
    _pulseCtrl.stop();
    setState(() => _isListening = false);
  }

  void _viewResults() {
    if (_bestPredictions.isEmpty) return;
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => ResultsScreen.fromPredictions(
          predictions: _bestPredictions,
          apiService: widget.apiService,
          sourceLabel: 'Live recording',
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final latest = _history.isNotEmpty ? _history.last.predictions : <Prediction>[];

    return Scaffold(
      appBar: AppBar(
        title: const Text('Listen Live'),
        actions: [
          if (_bestPredictions.isNotEmpty)
            TextButton(
              onPressed: _viewResults,
              child: const Text('View Results'),
            ),
        ],
      ),
      body: Column(
        children: [
          // Mic button
          Container(
            color: colors.surfaceContainerLow,
            padding: const EdgeInsets.symmetric(vertical: 40),
            child: Center(
              child: GestureDetector(
                onTap: _toggleListening,
                child: AnimatedBuilder(
                  animation: _pulseAnim,
                  builder: (_, child) => Transform.scale(
                    scale: _isListening ? _pulseAnim.value : 1.0,
                    child: child,
                  ),
                  child: Container(
                    width: 96,
                    height: 96,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: _isListening ? colors.error : colors.primary,
                      boxShadow: [
                        BoxShadow(
                          color: (_isListening ? colors.error : colors.primary)
                              .withOpacity(0.4),
                          blurRadius: 20,
                          spreadRadius: 4,
                        ),
                      ],
                    ),
                    child: Icon(
                      _isListening ? Icons.stop_rounded : Icons.mic_rounded,
                      size: 44,
                      color: colors.onPrimary,
                    ),
                  ),
                ),
              ),
            ),
          ),

          // Status
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 12),
            child: Text(
              _isListening
                  ? 'Listening… (${_history.length} windows)'
                  : _history.isEmpty
                      ? 'Tap the mic to start'
                      : 'Stopped · ${_history.length} windows analysed',
              style: Theme.of(context)
                  .textTheme
                  .bodyMedium
                  ?.copyWith(color: colors.onSurfaceVariant),
            ),
          ),

          if (_error != null)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Text(_error!,
                  style: TextStyle(color: colors.error), textAlign: TextAlign.center),
            ),

          // Live predictions
          if (latest.isNotEmpty) ...[
            const Divider(height: 1),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
              child: Row(
                children: [
                  Text('Latest window',
                      style: Theme.of(context).textTheme.labelLarge),
                ],
              ),
            ),
            Expanded(
              child: ListView.builder(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                itemCount: latest.length,
                itemBuilder: (_, i) => PredictionCard(
                  prediction: latest[i],
                  isTop: i == 0,
                  apiService: widget.apiService,
                ),
              ),
            ),
          ] else
            const Expanded(child: SizedBox()),
        ],
      ),
    );
  }
}
