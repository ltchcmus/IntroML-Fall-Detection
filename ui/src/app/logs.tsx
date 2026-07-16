import React, { useEffect, useState, useCallback } from 'react';
import { View, Text, StyleSheet, FlatList, ActivityIndicator, RefreshControl } from 'react-native';
import { ThemedView } from '@/components/themed-view';
import { ThemedText } from '@/components/themed-text';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

export default function LogsScreen() {
  const insets = useSafeAreaInsets();
  const [logs, setLogs] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);

  // Re-use IP from env or fallback
  const defaultIp = process.env.EXPO_PUBLIC_BACKEND_IP || '192.168.1.100';

  const fetchLogs = async () => {
    try {
      const response = await fetch(`http://${defaultIp}:8000/api/logs`);
      if (response.ok) {
        const data = await response.json();
        setLogs(data);
      }
    } catch (error) {
      console.error('Error fetching logs:', error);
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  };

  useEffect(() => {
    fetchLogs();
  }, []);

  const onRefresh = useCallback(() => {
    setRefreshing(true);
    fetchLogs();
  }, []);

  const renderItem = ({ item }: { item: any }) => {
    const isFall = item.fall_detected;
    return (
      <View style={[styles.card, isFall && styles.cardFall]}>
        <View style={styles.cardHeader}>
          <Text style={[styles.timeText, isFall && styles.textFall]}>
            {new Date(item.timestamp).toLocaleString()}
          </Text>
          <View style={[styles.badge, isFall ? styles.badgeFall : styles.badgeSafe]}>
            <Text style={styles.badgeText}>{isFall ? 'Fall Detected' : 'Safe'}</Text>
          </View>
        </View>
        <Text style={styles.detailText}>Person ID: {item.person_id}</Text>
        <Text style={styles.detailText}>Probability: {(item.fall_probability * 100).toFixed(1)}%</Text>
        <Text style={styles.detailText}>Sensitivity: {item.sensitivity.toUpperCase()}</Text>
      </View>
    );
  };

  return (
    <ThemedView style={[styles.container, { paddingTop: insets.top, paddingBottom: insets.bottom + 80 }]}>
      <Text style={styles.headerTitle}>Prediction History</Text>
      
      {loading ? (
        <View style={styles.center}>
          <ActivityIndicator size="large" color="#ffffff" />
        </View>
      ) : (
        <FlatList
          data={logs}
          keyExtractor={(item) => item.id.toString()}
          renderItem={renderItem}
          contentContainerStyle={styles.listContent}
          refreshControl={
            <RefreshControl refreshing={refreshing} onRefresh={onRefresh} tintColor="#fff" />
          }
          ListEmptyComponent={
            <View style={styles.center}>
              <Text style={{ color: '#aaa' }}>No prediction logs found.</Text>
            </View>
          }
        />
      )}
    </ThemedView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0A0A0A',
  },
  headerTitle: {
    fontSize: 28,
    fontWeight: 'bold',
    color: '#fff',
    paddingHorizontal: 20,
    paddingTop: 20,
    paddingBottom: 10,
  },
  listContent: {
    paddingHorizontal: 20,
    paddingBottom: 20,
  },
  center: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    minHeight: 200,
  },
  card: {
    backgroundColor: 'rgba(255,255,255,0.05)',
    borderRadius: 16,
    padding: 16,
    marginBottom: 12,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.1)',
  },
  cardFall: {
    backgroundColor: 'rgba(255,0,0,0.1)',
    borderColor: 'rgba(255,0,0,0.3)',
  },
  cardHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 10,
  },
  timeText: {
    fontSize: 16,
    color: '#ddd',
    fontWeight: '500',
  },
  textFall: {
    color: '#ff4d4d',
    fontWeight: 'bold',
  },
  detailText: {
    fontSize: 14,
    color: '#aaa',
    marginTop: 4,
  },
  badge: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 12,
  },
  badgeSafe: {
    backgroundColor: 'rgba(0, 255, 0, 0.2)',
  },
  badgeFall: {
    backgroundColor: 'rgba(255, 0, 0, 0.2)',
  },
  badgeText: {
    color: '#fff',
    fontSize: 12,
    fontWeight: 'bold',
  },
});
