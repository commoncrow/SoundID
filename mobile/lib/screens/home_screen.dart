import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../services/api_service.dart';
import '../services/audio_service.dart';
import 'listening_screen.dart';
import 'results_screen.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;

    return Scaffold(
      backgroundColor: colors.surface,
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              const SizedBox(height: 40),
              // Logo / hero
              Icon(Icons.noise_aware_rounded, size: 80, color: colors.primary),
              const SizedBox(height: 16),
              Text(
                'BirdID',
                style: Theme.of(context)
                    .textTheme
                    .displaySmall
                    ?.copyWith(fontWeight: FontWeight.bold, color: colors.primary),
              ),
              const SizedBox(height: 8),
              Text(
                'Karnataka Bird Calls',
                style: Theme.of(context)
                    .textTheme
                    .titleMedium
                    ?.copyWith(color: colors.onSurfaceVariant),
              ),
              const SizedBox(height: 60),

              // Listen live
              _ActionCard(
                icon: Icons.mic_rounded,
                title: 'Listen Live',
                subtitle: 'Identify birds in real time from your microphone',
                color: colors.primaryContainer,
                iconColor: colors.onPrimaryContainer,
                onTap: () => _startLive(context),
              ),
              const SizedBox(height: 16),

              // Upload file
              _ActionCard(
                icon: Icons.upload_file_rounded,
                title: 'Upload Recording',
                subtitle: 'Identify from a saved audio file',
                color: colors.secondaryContainer,
                iconColor: colors.onSecondaryContainer,
                onTap: () => _uploadFile(context),
              ),

              const Spacer(),
              Text(
                '~80 Karnataka species · EfficientNet-B1 · PCEN',
                style: Theme.of(context)
                    .textTheme
                    .bodySmall
                    ?.copyWith(color: colors.outline),
                textAlign: TextAlign.center,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Future<void> _startLive(BuildContext context) async {
    final audio = AudioService();
    final hasPermission = await audio.requestPermission();
    if (!hasPermission) {
      if (context.mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Microphone permission required')),
        );
      }
      return;
    }
    if (context.mounted) {
      Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => ListeningScreen(
            audioService: audio,
            apiService: context.read<ApiService>(),
          ),
        ),
      );
    }
  }

  Future<void> _uploadFile(BuildContext context) async {
    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['mp3', 'wav', 'flac', 'ogg', 'm4a', 'aac'],
    );
    if (result == null || result.files.single.path == null) return;

    final file = File(result.files.single.path!);
    final api = context.read<ApiService>();

    if (context.mounted) {
      Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => ResultsScreen.fromFile(file: file, apiService: api),
        ),
      );
    }
  }
}

class _ActionCard extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;
  final Color color;
  final Color iconColor;
  final VoidCallback onTap;

  const _ActionCard({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.color,
    required this.iconColor,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      elevation: 0,
      color: color,
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Row(
            children: [
              Icon(icon, size: 40, color: iconColor),
              const SizedBox(width: 16),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(title,
                        style: Theme.of(context)
                            .textTheme
                            .titleMedium
                            ?.copyWith(fontWeight: FontWeight.bold, color: iconColor)),
                    const SizedBox(height: 4),
                    Text(subtitle,
                        style: Theme.of(context)
                            .textTheme
                            .bodyMedium
                            ?.copyWith(color: iconColor.withOpacity(0.8))),
                  ],
                ),
              ),
              Icon(Icons.chevron_right_rounded, color: iconColor.withOpacity(0.6)),
            ],
          ),
        ),
      ),
    );
  }
}
