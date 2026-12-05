import { createElement, type ReactNode } from 'react'
import {
  callback,
  getHostComponent,
  type HybridView,
  type HybridViewMethods,
} from 'react-native-nitro-modules'

import CameraViewConfig from '../nitrogen/generated/shared/json/CameraViewConfig.json'
import type { CameraViewMethods, CameraViewProps } from './specs/CameraView.nitro'

/**
 * `getHostComponent` needs the generated config, not a codegen spec: the view
 * class itself is registered by the Nitro autolinking on both platforms.
 */
const CameraViewNative = getHostComponent<CameraViewProps, CameraViewMethods>(
  'CameraView',
  () => CameraViewConfig as never,
)

export interface CameraViewComponentProps extends CameraViewProps {
  children?: ReactNode
  /** Gives JS the hybrid: `getMaxZoom`, `focusAt`, and the props as properties. */
  hybridRef?: (view: HybridView<CameraViewProps, CameraViewMethods>) => void
}

/**
 * The React face of the view: it only wraps the two callback props the way
 * React requires — a plain function prop would be turned into `true` by the
 * renderer — and puts `children` above the preview. Everything else is native.
 */
export function CameraView({
  onResult,
  onPayloads,
  hybridRef,
  children,
  ...props
}: CameraViewComponentProps) {
  return createElement(
    CameraViewNative,
    {
      ...props,
      onResult: onResult ? callback(onResult) : undefined,
      onPayloads: onPayloads ? callback(onPayloads) : undefined,
      hybridRef: hybridRef ? callback(hybridRef) : undefined,
    },
    children,
  )
}

export type { CameraViewMethods, CameraViewProps, HybridViewMethods }
