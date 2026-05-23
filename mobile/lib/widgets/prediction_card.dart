import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';

import '../models/prediction.dart';
import '../services/api_service.dart';

class PredictionCard extends StatefulWidget {
  final Prediction prediction;
  final bool isTop;
  final bool initiallyExpanded;
  final ApiService apiService;

  const PredictionCard({
    super.key,
    required this.prediction,
    required this.apiService,
    this.isTop = false,
    this.initiallyExpanded = false,
  });

  @override
  State<PredictionCard> createState() => _PredictionCardState();
}

class _PredictionCardState extends State<PredictionCard> {
  late bool _expanded;

  @override
  void initState() {
    super.initState();
    _expanded = widget.initiallyExpanded;
  }

  void _submitCorrection() {
    showDialog<void>(
      context: context,
      builder: (_) => _CorrectionDialog(
        prediction: widget.prediction,
        apiService: widget.apiService,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final p = widget.prediction;
    final colors = Theme.of(context).colorScheme;
    final confidencePct = (p.confidence * 100).toStringAsFixed(1);

    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      elevation: widget.isTop ? 2 : 0,
      color: widget.isTop ? colors.primaryContainer : colors.surfaceContainerLow,
      child: Column(
        children: [
          // Header row
          InkWell(
            borderRadius: BorderRadius.circular(12),
            onTap: () => setState(() => _expanded = !_expanded),
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Row(
                children: [
                  // Rank badge
                  Container(
                    width: 32,
                    height: 32,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: widget.isTop ? colors.primary : colors.outlineVariant,
                    ),
                    alignment: Alignment.center,
                    child: Text(
                      '${p.rank}',
                      style: TextStyle(
                        color: widget.isTop ? colors.onPrimary : colors.onSurface,
                        fontWeight: FontWeight.bold,
                        fontSize: 13,
                      ),
                    ),
                  ),
                  const SizedBox(width: 12),

                  // Species names + confidence bar
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          p.commonName ?? p.species,
                          style: Theme.of(context).textTheme.titleMedium?.copyWith(
                                fontWeight: FontWeight.bold,
                                color: widget.isTop
                                    ? colors.onPrimaryContainer
                                    : colors.onSurface,
                              ),
                        ),
                        if (p.commonName != null)
                          Text(
                            p.species,
                            style: Theme.of(context).textTheme.bodySmall?.copyWith(
                                  fontStyle: FontStyle.italic,
                                  color: colors.onSurfaceVariant,
                                ),
                          ),
                        const SizedBox(height: 6),
                        Row(
                          children: [
                            Expanded(
                              child: ClipRRect(
                                borderRadius: BorderRadius.circular(4),
                                child: LinearProgressIndicator(
                                  value: p.confidence,
                                  backgroundColor: colors.outlineVariant.withOpacity(0.3),
                                  color: widget.isTop ? colors.primary : colors.secondary,
                                  minHeight: 6,
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            Text(
                              '$confidencePct%',
                              style: Theme.of(context).textTheme.labelMedium?.copyWith(
                                    fontWeight: FontWeight.bold,
                                    color: colors.onSurfaceVariant,
                                  ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  Icon(
                    _expanded ? Icons.expand_less_rounded : Icons.expand_more_rounded,
                    color: colors.onSurfaceVariant,
                  ),
                ],
              ),
            ),
          ),

          // Expanded details
          if (_expanded) ...[
            const Divider(height: 1, indent: 16, endIndent: 16),
            _DetailsSection(prediction: p),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.end,
                children: [
                  TextButton.icon(
                    onPressed: _submitCorrection,
                    icon: const Icon(Icons.flag_outlined, size: 16),
                    label: const Text('Wrong?'),
                    style: TextButton.styleFrom(
                      foregroundColor: colors.error,
                      textStyle: Theme.of(context).textTheme.labelMedium,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ],
      ),
    );
  }
}

class _DetailsSection extends StatelessWidget {
  final Prediction p;

  const _DetailsSection({required this.p});

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final b = p.behaviour;
    final m = p.media;
    final l = p.location;

    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          // Macaulay photo
          if (m?.photoUrl != null) ...[
            ClipRRect(
              borderRadius: BorderRadius.circular(8),
              child: CachedNetworkImage(
                imageUrl: m!.photoUrl!,
                height: 160,
                width: double.infinity,
                fit: BoxFit.cover,
                placeholder: (_, __) => Container(
                  height: 160,
                  color: colors.surfaceContainerHighest,
                  child: const Center(child: CircularProgressIndicator()),
                ),
                errorWidget: (_, __, ___) => const SizedBox.shrink(),
              ),
            ),
            if (m.photoCredit != null)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: Text(
                  'Photo: ${m.photoCredit}',
                  style: Theme.of(context)
                      .textTheme
                      .bodySmall
                      ?.copyWith(color: colors.outline),
                ),
              ),
            const SizedBox(height: 12),
          ],

          // Location frequency
          if (l != null && (l.frequency != null || l.recentObservations > 0)) ...[
            _InfoRow(
              icon: Icons.location_on_outlined,
              label: l.frequency != null
                  ? 'Nearby (${(l.frequency! * 100).toStringAsFixed(0)}% frequency, '
                      '${l.recentObservations} recent obs)'
                  : '${l.recentObservations} recent observations nearby',
            ),
            const SizedBox(height: 6),
          ],

          // Behaviour details
          if (b != null) ...[
            if (b.diet != null) _InfoRow(icon: Icons.restaurant_menu_outlined, label: b.diet!),
            if (b.perch != null)
              _InfoRow(icon: Icons.park_outlined, label: 'Perch: ${b.perch}'),
            if (b.iucnStatus != null)
              _InfoRow(
                icon: Icons.eco_outlined,
                label: 'IUCN ${b.iucnStatus}'
                    '${b.populationTrend != null ? ' · ${b.populationTrend}' : ''}',
              ),
            if (b.habitat.isNotEmpty) ...[
              const SizedBox(height: 8),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: b.habitat
                    .map((h) => Chip(
                          label: Text(h.replaceAll('_', ' ')),
                          labelStyle:
                              Theme.of(context).textTheme.labelSmall,
                          padding: EdgeInsets.zero,
                          visualDensity: VisualDensity.compact,
                        ))
                    .toList(),
              ),
            ],
            if (b.breedingMonths.isNotEmpty) ...[
              const SizedBox(height: 10),
              _BreedingCalendar(months: b.breedingMonths),
            ],
            if (b.notes != null) ...[
              const SizedBox(height: 10),
              Text(
                b.notes!,
                style: Theme.of(context)
                    .textTheme
                    .bodySmall
                    ?.copyWith(color: colors.onSurfaceVariant),
              ),
            ],
          ],
        ],
      ),
    );
  }
}

class _InfoRow extends StatelessWidget {
  final IconData icon;
  final String label;

  const _InfoRow({required this.icon, required this.label});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 3),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, size: 16, color: Theme.of(context).colorScheme.primary),
          const SizedBox(width: 8),
          Expanded(
            child: Text(label, style: Theme.of(context).textTheme.bodySmall),
          ),
        ],
      ),
    );
  }
}

class _BreedingCalendar extends StatelessWidget {
  final List<int> months;

  const _BreedingCalendar({required this.months});

  static const _abbr = ['J','F','M','A','M','J','J','A','S','O','N','D'];

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text('Breeding season',
            style: Theme.of(context).textTheme.labelSmall?.copyWith(color: colors.outline)),
        const SizedBox(height: 4),
        Row(
          children: List.generate(12, (i) {
            final active = months.contains(i + 1);
            return Expanded(
              child: Container(
                height: 20,
                margin: const EdgeInsets.symmetric(horizontal: 1),
                decoration: BoxDecoration(
                  color: active ? colors.primary : colors.outlineVariant.withOpacity(0.2),
                  borderRadius: BorderRadius.circular(3),
                ),
                alignment: Alignment.center,
                child: Text(
                  _abbr[i],
                  style: TextStyle(
                    fontSize: 9,
                    color: active ? colors.onPrimary : colors.outline,
                    fontWeight: active ? FontWeight.bold : FontWeight.normal,
                  ),
                ),
              ),
            );
          }),
        ),
      ],
    );
  }
}

// -----------------------------------------------------------------------
// Correction dialog
// -----------------------------------------------------------------------

class _CorrectionDialog extends StatefulWidget {
  final Prediction prediction;
  final ApiService apiService;

  const _CorrectionDialog({required this.prediction, required this.apiService});

  @override
  State<_CorrectionDialog> createState() => _CorrectionDialogState();
}

class _CorrectionDialogState extends State<_CorrectionDialog> {
  final _controller = TextEditingController();
  bool _submitting = false;

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Report wrong ID'),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Predicted: ${widget.prediction.displayName}',
            style: Theme.of(context).textTheme.bodySmall,
          ),
          const SizedBox(height: 12),
          TextField(
            controller: _controller,
            decoration: const InputDecoration(
              labelText: 'Correct species (optional)',
              hintText: 'e.g. Red-vented Bulbul',
              border: OutlineInputBorder(),
            ),
            textCapitalization: TextCapitalization.words,
          ),
        ],
      ),
      actions: [
        TextButton(
          onPressed: _submitting ? null : () => Navigator.pop(context),
          child: const Text('Cancel'),
        ),
        FilledButton(
          onPressed: _submitting ? null : _submit,
          child: _submitting
              ? const SizedBox(
                  width: 16,
                  height: 16,
                  child: CircularProgressIndicator(strokeWidth: 2))
              : const Text('Submit'),
        ),
      ],
    );
  }

  Future<void> _submit() async {
    setState(() => _submitting = true);
    try {
      await widget.apiService.submitCorrection(
        predictedSpecies: widget.prediction.species,
        correctSpecies: _controller.text.trim().isEmpty ? null : _controller.text.trim(),
        confidence: widget.prediction.confidence,
      );
      if (mounted) {
        Navigator.pop(context);
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Thanks — correction recorded!')),
        );
      }
    } catch (e) {
      if (mounted) {
        setState(() => _submitting = false);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Could not submit: $e')),
        );
      }
    }
  }
}
