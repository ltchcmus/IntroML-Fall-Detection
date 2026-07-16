import React, { useState, useEffect, useRef } from 'react';
import { StyleSheet, View, Text, TouchableOpacity, Switch, Platform, Modal, TextInput, Animated } from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import { BlurView } from 'expo-blur';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

export default function App() {
  const [permission, requestPermission] = useCameraPermissions();
  const [isStreaming, setIsStreaming] = useState(false);
  const [sensitivity, setSensitivity] = useState('medium');
  const [result, setResult] = useState<any>(null);
  
  const insets = useSafeAreaInsets();

  // IP configuration
  const defaultIp = process.env.EXPO_PUBLIC_BACKEND_IP || '192.168.1.100';
  const [ipAddress, setIpAddress] = useState(defaultIp);
  
  const [showSettings, setShowSettings] = useState(false);
  
  const cameraRef = useRef<any>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const isCapturingRef = useRef(false);

  // Animation for "Fall Detected" alert
  const alertAnim = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    return () => stopStreaming();
  }, []);

  useEffect(() => {
    if (result && result.fall_detected) {
      Animated.sequence([
        Animated.timing(alertAnim, { toValue: 1, duration: 300, useNativeDriver: true }),
        Animated.delay(2000),
        Animated.timing(alertAnim, { toValue: 0, duration: 300, useNativeDriver: true })
      ]).start();
    }
  }, [result]);

  const startStreaming = () => {
    if (isStreaming) return;
    
    const wsUrl = `ws://${ipAddress}:8000/ws/stream?camera_id=cam_01&sensitivity=${sensitivity}`;
    const ws = new WebSocket(wsUrl);
    
    ws.onopen = () => {
      console.log('WebSocket connected');
      setIsStreaming(true);
      isCapturingRef.current = true;
      
      const captureFrame = async () => {
        if (!isCapturingRef.current || ws.readyState !== WebSocket.OPEN) return;
        
        try {
          if (cameraRef.current) {
            const pic = await cameraRef.current.takePictureAsync({
              quality: 0.1,
              base64: true,
              skipProcessing: true,
              shutterSound: false
            });
            if (pic && pic.base64 && isCapturingRef.current) {
              ws.send(pic.base64);
            }
          }
        } catch (e) {
          console.log("Error capturing frame", e);
        }
        
        if (isCapturingRef.current) {
          setTimeout(captureFrame, 100);
        }
      };
      
      captureFrame();
    };

    ws.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data);
        console.log("Received AI Result:", data);
        setResult(data);
      } catch (err) {
        console.log("Error parsing result", err);
      }
    };

    ws.onerror = (e) => {
      console.log('WebSocket error', e);
      stopStreaming();
    };

    ws.onclose = () => {
      console.log('WebSocket closed');
      stopStreaming();
    };

    wsRef.current = ws;
  };

  const stopStreaming = () => {
    setIsStreaming(false);
    isCapturingRef.current = false;
    
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setResult(null);
  };

  if (!permission) return <View />;
  if (!permission.granted) {
    return (
      <View style={styles.container}>
        <Text style={{ textAlign: 'center', color: 'white', marginBottom: 20 }}>We need your permission to show the camera</Text>
        <TouchableOpacity onPress={requestPermission} style={styles.button}>
          <Text style={styles.buttonText}>Grant Permission</Text>
        </TouchableOpacity>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      {/* Background Gradient / Color */}
      <View style={StyleSheet.absoluteFillObject} style={{ backgroundColor: '#0A0A0A', flex: 1, position: 'absolute', width: '100%', height: '100%' }} />

      {/* Main Content */}
      <View style={[styles.mainContent, { paddingTop: Math.max(insets.top, 40) }]}>
        
        {/* Top Bar (Glassmorphism) */}
        <BlurView intensity={30} style={styles.topBar} tint="dark">
          <TouchableOpacity style={styles.iconBtn} onPress={() => setShowSettings(true)}>
            <Text style={styles.iconText}>⚙️</Text>
          </TouchableOpacity>
          <View style={styles.statusBadge}>
            <View style={[styles.statusDot, { backgroundColor: isStreaming ? '#00FF00' : '#FF3B30' }]} />
            <Text style={styles.statusText}>{isStreaming ? 'LIVE' : 'STANDBY'}</Text>
          </View>
          <TouchableOpacity style={styles.iconBtn} onPress={() => setSensitivity(s => s === 'high' ? 'low' : s === 'low' ? 'medium' : 'high')}>
            <Text style={styles.iconText}>🎯 {sensitivity.toUpperCase()}</Text>
          </TouchableOpacity>
        </BlurView>

        {/* Settings Modal */}
        <Modal visible={showSettings} animationType="fade" transparent={true}>
          <BlurView intensity={50} tint="dark" style={styles.modalContainer}>
            <View style={styles.modalContent}>
              <Text style={styles.modalTitle}>Configuration</Text>
              
              <Text style={styles.label}>Backend IP Address</Text>
              <TextInput
                style={styles.input}
                value={ipAddress}
                onChangeText={setIpAddress}
                keyboardType="numeric"
                placeholderTextColor="#666"
              />

              <Text style={styles.label}>AI Sensitivity</Text>
              <View style={styles.sensitivityRow}>
                {['low', 'medium', 'high'].map(s => (
                  <TouchableOpacity 
                    key={s} 
                    style={[styles.senBtn, sensitivity === s && styles.senBtnActive]}
                    onPress={() => setSensitivity(s)}
                  >
                    <Text style={[styles.senBtnText, sensitivity === s && { color: '#fff' }]}>{s.toUpperCase()}</Text>
                  </TouchableOpacity>
                ))}
              </View>

              <TouchableOpacity style={styles.closeButton} onPress={() => setShowSettings(false)}>
                <Text style={styles.buttonText}>Save & Close</Text>
              </TouchableOpacity>
            </View>
          </BlurView>
        </Modal>

        {/* Camera Feed */}
        <View style={styles.cameraWrapper}>
          <CameraView 
            style={styles.camera} 
            facing="back"
            ref={cameraRef}
          />
          
          {/* Enhanced Bounding Box */}
          {result && result.bounding_box && (
            <View style={[
              styles.boundingBox, 
              { 
                borderColor: result.fall_detected ? '#FF3B30' : '#34C759',
                left: '20%', 
                top: '20%',
                width: '60%',
                height: '60%'
              }
            ]}>
              <BlurView intensity={80} tint={result.fall_detected ? "dark" : "light"} style={[styles.boxLabel, { backgroundColor: result.fall_detected ? 'rgba(255, 59, 48, 0.8)' : 'rgba(52, 199, 89, 0.8)' }]}>
                <Text style={styles.boxLabelText}>{result.person_id}</Text>
                {result.timestamp && (
                  <Text style={styles.boxTimeText}>{new Date(result.timestamp).toLocaleTimeString()}</Text>
                )}
              </BlurView>
            </View>
          )}

          {/* Animated Fall Alert */}
          <Animated.View style={[
            styles.alertOverlay,
            {
              opacity: alertAnim,
              transform: [{
                scale: alertAnim.interpolate({
                  inputRange: [0, 1],
                  outputRange: [0.8, 1]
                })
              }]
            }
          ]}>
            <BlurView intensity={70} tint="dark" style={styles.alertBlur}>
              <Text style={styles.alertIcon}>🚨</Text>
              <Text style={styles.alertText}>FALL DETECTED</Text>
              {result && (
                <Text style={styles.alertSubText}>Confidence: {(result.fall_probability * 100).toFixed(1)}%</Text>
              )}
            </BlurView>
          </Animated.View>
        </View>

        {/* Bottom Controls */}
        <View style={[styles.bottomBar, { paddingBottom: Math.max(insets.bottom, 20) }]}>
          <TouchableOpacity 
            style={[styles.streamButton, isStreaming && styles.streamButtonActive]} 
            onPress={isStreaming ? stopStreaming : startStreaming}
            activeOpacity={0.8}
          >
            <BlurView intensity={40} tint={isStreaming ? "dark" : "light"} style={styles.streamButtonInner}>
              <Text style={styles.streamButtonText}>
                {isStreaming ? 'STOP TRACKING' : 'START TRACKING'}
              </Text>
            </BlurView>
          </TouchableOpacity>
        </View>

      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },
  mainContent: {
    flex: 1,
    display: 'flex',
    flexDirection: 'column',
  },
  topBar: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingVertical: 15,
    marginHorizontal: 15,
    borderRadius: 20,
    overflow: 'hidden',
    zIndex: 10,
    marginBottom: 15,
  },
  iconBtn: {
    padding: 10,
  },
  iconText: {
    fontSize: 16,
    color: '#fff',
    fontWeight: '600',
  },
  statusBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 12,
  },
  statusDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    marginRight: 6,
  },
  statusText: {
    color: '#fff',
    fontWeight: 'bold',
    fontSize: 12,
    letterSpacing: 1,
  },
  cameraWrapper: {
    flex: 1,
    marginHorizontal: 15,
    borderRadius: 30,
    overflow: 'hidden',
    backgroundColor: '#111',
    position: 'relative',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.1)',
  },
  camera: {
    flex: 1,
  },
  boundingBox: {
    position: 'absolute',
    borderWidth: 3,
    borderRadius: 8,
    backgroundColor: 'transparent',
  },
  boxLabel: {
    position: 'absolute',
    top: -40,
    left: -3,
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
    overflow: 'hidden',
  },
  boxLabelText: {
    color: 'white',
    fontWeight: 'bold',
    fontSize: 14,
  },
  boxTimeText: {
    color: 'rgba(255,255,255,0.8)',
    fontSize: 10,
  },
  alertOverlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'center',
    alignItems: 'center',
    pointerEvents: 'none',
  },
  alertBlur: {
    padding: 30,
    borderRadius: 24,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: 'rgba(255, 59, 48, 0.5)',
    overflow: 'hidden',
  },
  alertIcon: {
    fontSize: 48,
    marginBottom: 10,
  },
  alertText: {
    color: '#FF3B30',
    fontSize: 28,
    fontWeight: '900',
    letterSpacing: 2,
  },
  alertSubText: {
    color: '#fff',
    fontSize: 16,
    marginTop: 8,
    fontWeight: '500',
  },
  bottomBar: {
    paddingTop: 20,
    alignItems: 'center',
    paddingHorizontal: 20,
  },
  streamButton: {
    width: '100%',
    height: 60,
    borderRadius: 30,
    overflow: 'hidden',
    backgroundColor: '#007AFF', // Fallback color
  },
  streamButtonActive: {
    backgroundColor: '#FF3B30',
  },
  streamButtonInner: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
  },
  streamButtonText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '800',
    letterSpacing: 1.5,
  },
  modalContainer: {
    flex: 1,
    justifyContent: 'center',
    padding: 20,
  },
  modalContent: {
    backgroundColor: '#1C1C1E',
    padding: 25,
    borderRadius: 24,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.1)',
  },
  modalTitle: {
    fontSize: 24,
    fontWeight: 'bold',
    color: '#fff',
    marginBottom: 25,
    textAlign: 'center',
  },
  label: {
    fontSize: 14,
    fontWeight: '600',
    color: '#8E8E93',
    marginTop: 15,
    marginBottom: 8,
    textTransform: 'uppercase',
  },
  input: {
    backgroundColor: '#2C2C2E',
    color: '#fff',
    padding: 15,
    borderRadius: 12,
    fontSize: 16,
  },
  sensitivityRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 10,
  },
  senBtn: {
    flex: 1,
    padding: 12,
    backgroundColor: '#2C2C2E',
    borderRadius: 12,
    alignItems: 'center',
  },
  senBtnActive: {
    backgroundColor: '#007AFF',
  },
  senBtnText: {
    color: '#8E8E93',
    fontWeight: 'bold',
    fontSize: 14,
  },
  closeButton: {
    backgroundColor: '#fff',
    padding: 16,
    borderRadius: 16,
    alignItems: 'center',
    marginTop: 30,
  },
  buttonText: {
    color: '#000',
    fontSize: 16,
    fontWeight: 'bold',
  },
  button: {
    backgroundColor: '#007AFF',
    padding: 15,
    borderRadius: 10,
  }
});
