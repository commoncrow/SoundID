import 'dart:io';

import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';

import '../models/prediction.dart';
import '../services/api_service.dart';
import '../widgets/prediction_card.dart';

/// Accepts either pre-computed predictions (from streaming) or a file to upload.
class ResultsScreen extends StatefulWidget {
  final File? audioFile;
  final List<Prediction>? initialPredictions;
  final ApiService apiService;
  final String sourceLabel;

  const ResultsScreen._({
    this.audioFile,
    this.initialPredictions,
    required this.apiService,
    required this.sourceLabel,
  });

  factory ResultsScreen.fromFile({
    required File file,
    required ApiService apiService,
    double? lat,
    double? lng,
  }) =>
      ResultsScreen._(
        audioFile: file,
        apiService: apiService,
        sourceLabel: file.path.split('/').last,
      );

  factory ResultsScreen.fromPredictions({
    required List<Prediction> predictions,
    required ApiService apiService,
    required String sourceLabel,
  }) =>
      ResultsScreen._(
        initialPredictions: predictions,
        apiService: apiService,
        sourceLabel: sourceLabel,
      );

  @override
  State<ResultsScreen> createState() => _ResultsScreenState();
}

class _ResultsScreenState extends State<ResultsScreen> {
  List<Prediction>? _predictions;
  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    if (widget.initialPredictions != null) {
      _predictions = widget.initialPredictions;
      _loading = false;
    } else {
      _uploadAndIdentify();
    }
  }

  Future<void> _uploadAndIdentify() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final result = await widget.apiService.identify(
        widget.audioFile!,
        enrich: true,
      );
      setState(() {
        _predictions = result.predictions;
        _loading = false;
      });
    } catch (e) {
      setState(() {
        _error = e.toString();
        _loading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Results'),
        subtitle: Text(
          widget.sourceLabel,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
        ),
        actions: [
          if (widget.audioFile != null && !_loading)
            IconButton(
              icon: const Icon(Icons.refresh_rounded),
              tooltip: 'Re-analyse',
              onPressed: _uploadAndIdentify,
            ),
        ],
      ),
      body: _buildBody(context),
    );
  }

  Widget _buildBody(BuildContext context) {
    if (_loading) {
      return const Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            CircularProgressIndicator(),
            SizedBox(height: 16),
            Text('Analysing recording…'),
          ],
        ),
      );
    }

    if (_error != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.error_outline_rounded,
                  size: 48, color: Theme.of(context).colorScheme.error),
              const SizedBox(height: 12),
              Text(_error!, textAlign: TextAlign.center),
              const SizedBox(height: 16),
              FilledButton(
                onPressed: _uploadAndIdentify,
                child: const Text('Retry'),
              ),
            ],
          ),
        ),
      );
    }

    if (_predictions == null || _predictions!.isEmpty) {
      return const Center(
        child: Padding(
          padding: EdgeInsets.all(32),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.hearing_disabled_rounded, size: 48),
              SizedBox(height: 12),
              Text(
                'No bird calls detected.\nTry a recording with less background noise.',
                textAlign: TextAlignAlign.center,
              ),
            ],
          ),
        ),
      );
    }

    return ListView.builder(
      padding: const EdgeInsets.all(16),
      itemCount: _predictions!.length,
      itemBuilder: (ctx, i) => PredictionCard(
        prediction: _predictions![i],
        isTop: i == 0,
        initiallyExpanded: i == 0,
        apiService: widget.apiService,
      ),
    );
  }
}
