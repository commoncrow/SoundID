/// Data models for BirdID API responses.

class Prediction {
  final String species;
  final String? commonName;
  final double confidence;
  final int rank;
  final SpeciesBehaviour? behaviour;
  final MediaAssets? media;
  final LocationLikelihood? location;

  const Prediction({
    required this.species,
    required this.confidence,
    required this.rank,
    this.commonName,
    this.behaviour,
    this.media,
    this.location,
  });

  String get displayName => commonName ?? species;

  factory Prediction.fromJson(Map<String, dynamic> json) => Prediction(
        species: json['species'] as String,
        commonName: json['common_name'] as String?,
        confidence: (json['confidence'] as num).toDouble(),
        rank: json['rank'] as int,
        behaviour: json['behaviour'] != null
            ? SpeciesBehaviour.fromJson(json['behaviour'] as Map<String, dynamic>)
            : null,
        media: json['media'] != null
            ? MediaAssets.fromJson(json['media'] as Map<String, dynamic>)
            : null,
        location: json['location'] != null
            ? LocationLikelihood.fromJson(json['location'] as Map<String, dynamic>)
            : null,
      );
}

class SpeciesBehaviour {
  final List<String> habitat;
  final String? perch;
  final String? diet;
  final List<int> breedingMonths;
  final String? iucnStatus;
  final String? populationTrend;
  final String? notes;

  const SpeciesBehaviour({
    required this.habitat,
    required this.breedingMonths,
    this.perch,
    this.diet,
    this.iucnStatus,
    this.populationTrend,
    this.notes,
  });

  factory SpeciesBehaviour.fromJson(Map<String, dynamic> json) => SpeciesBehaviour(
        habitat: List<String>.from(json['habitat'] as List? ?? []),
        breedingMonths: List<int>.from(json['breeding_months'] as List? ?? []),
        perch: json['perch'] as String?,
        diet: json['diet'] as String?,
        iucnStatus: json['iucn_status'] as String?,
        populationTrend: json['population_trend'] as String?,
        notes: json['notes'] as String?,
      );
}

class MediaAssets {
  final String? photoUrl;
  final String? photoCredit;
  final String? audioUrl;
  final String? videoUrl;
  final String? catalogUrl;

  const MediaAssets({
    this.photoUrl,
    this.photoCredit,
    this.audioUrl,
    this.videoUrl,
    this.catalogUrl,
  });

  factory MediaAssets.fromJson(Map<String, dynamic> json) => MediaAssets(
        photoUrl: json['photo_url'] as String?,
        photoCredit: json['photo_credit'] as String?,
        audioUrl: json['audio_url'] as String?,
        videoUrl: json['video_url'] as String?,
        catalogUrl: json['catalog_url'] as String?,
      );
}

class LocationLikelihood {
  final double? frequency;
  final int recentObservations;

  const LocationLikelihood({this.frequency, required this.recentObservations});

  factory LocationLikelihood.fromJson(Map<String, dynamic> json) => LocationLikelihood(
        frequency: (json['frequency'] as num?)?.toDouble(),
        recentObservations: json['recent_observations'] as int? ?? 0,
      );
}

class IdentifyResult {
  final List<Prediction> predictions;
  final double durationS;
  final int segmentsProcessed;
  final double inferenceMs;
  final double? enrichmentMs;

  const IdentifyResult({
    required this.predictions,
    required this.durationS,
    required this.segmentsProcessed,
    required this.inferenceMs,
    this.enrichmentMs,
  });

  factory IdentifyResult.fromJson(Map<String, dynamic> json) => IdentifyResult(
        predictions: (json['predictions'] as List)
            .map((e) => Prediction.fromJson(e as Map<String, dynamic>))
            .toList(),
        durationS: (json['duration_s'] as num).toDouble(),
        segmentsProcessed: json['segments_processed'] as int,
        inferenceMs: (json['inference_ms'] as num).toDouble(),
        enrichmentMs: (json['enrichment_ms'] as num?)?.toDouble(),
      );
}

class StreamPrediction {
  final List<Prediction> predictions;
  final double timestampS;
  final double bufferFillS;
  final int segmentsProcessed;

  const StreamPrediction({
    required this.predictions,
    required this.timestampS,
    required this.bufferFillS,
    required this.segmentsProcessed,
  });

  factory StreamPrediction.fromJson(Map<String, dynamic> json) => StreamPrediction(
        predictions: (json['predictions'] as List)
            .map((e) => Prediction.fromJson(e as Map<String, dynamic>))
            .toList(),
        timestampS: (json['timestamp_s'] as num).toDouble(),
        bufferFillS: (json['buffer_fill_s'] as num).toDouble(),
        segmentsProcessed: json['segments_processed'] as int? ?? 0,
      );
}
